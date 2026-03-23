/**
 * Neural-Sight v3.0 — Production Frontend
 * Blind-First, Multilingual, Goal-Oriented AI Vision Assistant
 */

// ─── Audio Radar ─────────────────────────────────────────────────────────────
class AudioRadar {
    constructor() {
        this.ctx = null;
        this.interval = null;
    }

    beep(freq = 880, duration = 50, vol = 0.05) {
        if (!this.ctx) {
            this.ctx = new (window.AudioContext || window.webkitAudioContext)();
        }
        if (this.ctx.state === 'suspended') {
            this.ctx.resume().catch(() => { });
        }
        if (this.ctx.state === 'suspended') return;
        const osc = this.ctx.createOscillator();
        const gain = this.ctx.createGain();
        osc.connect(gain);
        gain.connect(this.ctx.destination);
        osc.type = 'sine';
        osc.frequency.setValueAtTime(freq, this.ctx.currentTime);
        gain.gain.setValueAtTime(vol, this.ctx.currentTime);
        gain.gain.exponentialRampToValueAtTime(0.001, this.ctx.currentTime + duration / 1000);
        osc.start();
        osc.stop(this.ctx.currentTime + duration / 1000);
    }

    // Proximity radar: faster + higher pitch as object gets closer
    startProximity(areaRatio) {
        clearInterval(this.interval);
        if (areaRatio <= 0) return;
        const intervalMs = Math.max(100, 900 - areaRatio * 4000);
        const freq = 400 + areaRatio * 1800;
        this.interval = setInterval(() => this.beep(freq, 40, 0.04), intervalMs);
    }

    stop() {
        clearInterval(this.interval);
        this.interval = null;
    }
}

// ─── Main App ─────────────────────────────────────────────────────────────────
class NeuralSightApp {
    constructor() {
        this.videoEl = document.getElementById('video');
        this.overlayEl = document.getElementById('overlay');
        this.instructionEl = document.getElementById('instruction');

        // Reusable off-screen canvas
        this._canvas = document.createElement('canvas');
        this._canvas.width = 640;
        this._canvas.height = 480;
        this._ctx2d = this._canvas.getContext('2d');

        this.radar = new AudioRadar();
        this.isSending = false;
        this.isSpeaking = false;
        this.isUserSpeaking = false;
        this._isListeningLogical = false; // Tracks if voice interaction is active (vs auto-restart)
        this.currentTarget = '';       // Extracted noun from user command
        this.phase = 'idle';
        this.currentLang = 'zh-CN'; // Default: Chinese
        this.lastInstruction = '';
        this.lastSpeakTime = 0;
        this._speakTimer = null;
        this._pendingCommand = null;  // Buffer last command if TTS is busy

        this.init();
    }

    // ─── Initialisation ───────────────────────────────────────────────────────

    async init() {
        await this.setupCamera();
        this.setupSpeechRecognition();

        // Connect High-Availability WebSocket instead of HTTP polling
        this.ws = new WebSocket(`ws://${location.host}/ws/infer`);
        this.ws.binaryType = 'blob';

        this.ws.onmessage = (event) => {
            const data = JSON.parse(event.data);
            console.log('[NeuralSight] ws.onmessage:', data);
            this.isSending = false; // Release lock for next frame

            if (data.instruction && data.instruction.includes("抓到了，指引完成！任务结束。")) {
                this.speakThen(data.instruction, () => this._resetAfterCompletion());
                return; // 防止后续 sendFrame 递归死循环
            }   

            if (data.error) {
                setTimeout(() => this.sendFrame(), 100);
                return;
            }

            this.phase = data.phase || 'idle';

            // --- 核心修复：更严谨的 UI 更新逻辑 ---
            if (this.currentTarget) {
                // 只有当后端真的传回了有效的引导词（非空）时，才更新 UI
                if (data.instruction && data.instruction.trim() !== "") {
                    this.instructionEl.textContent = data.instruction;
                } 
                // 如果后端返回指令为空，但我们还在搜索相位，保留“正在寻找 [目标]”
                else if (this.phase === 'searching' || this.phase === 'locked') {
                    const prefix = this.currentLang === 'zh-CN' ? '正在寻找：' : 'Searching for: ';
                    this.instructionEl.textContent = prefix + this.currentTarget;
                }
            } else {
                // 没目标时才显示等待指令
                this.instructionEl.textContent =
                    this.currentLang === 'zh-CN' ? '等待您的指令…' : 'Awaiting your command…';
            }

            this._updateRadar(this.phase, data.distance_ratio || 0);
            this._updateHaptic(this.phase, data.distance_ratio || 0);
            this._updateStats(data.distance_ratio || 0, data);

            if (this.phase === 'searching' && !data.target_detected) {
                this.radar.stop();
            }

            if (data.instruction && this.phase !== 'idle' && this.phase !== 'completed') {
                this._maybeSpeak(data.instruction, this.phase, data.distance_ratio);
            }
            if (data.instruction && data.phase === 'completed') {
                this._maybeSpeak(data.instruction, data.phase, 1.0);
            }

            // Unlocked FPS: Immediately push next frame upon resolution of previous
            this.sendFrame();
        };

        this.ws.onopen = () => {
            this.sendFrame(); // kick off the ultra-low-latency recursive loop
        };

        this.ws.onclose = () => {
            console.warn("WebSocket closed, reloading...");
            setTimeout(() => location.reload(), 2000);
        };

        // Startup greeting — start listening only after TTS ends
        this.speakThen(
            this.currentLang === 'zh-CN'
                ? 'Neural Sight 已就绪。请告诉我您想找什么，例如：帮我找杯子。'
                : 'Neural Sight is ready. Tell me what to find, for example: find my cup.',
            () => this._startListening(true)
        );
    }

    async setupCamera() {
        const tryGet = async (constraints) => {
            const stream = await navigator.mediaDevices.getUserMedia(constraints);
            this.videoEl.srcObject = stream;
            await new Promise(r => { this.videoEl.onloadedmetadata = r; });
            // Only set canvas INTERNAL resolution to match camera native dims.
            // Display sizing is handled entirely by CSS (width:100% on the video element).
            this.overlayEl.width = this.videoEl.videoWidth || 640;
            this.overlayEl.height = this.videoEl.videoHeight || 480;
        };

        try {
            // First attempt: Request highest priority HD camera with SAFE facingMode
            // (Web Speech SR will manage its own audio streams)
            await tryGet({
                video: {
                    width: { ideal: 1920 },
                    height: { ideal: 1080 },
                    facingMode: { ideal: 'environment' } // Avoid hard requirement which causes PC failures
                }
            });
        } catch {
            try {
                // Fallback attempt: basic generic video
                await tryGet({ video: true });
                this._sayStatus(
                    this.currentLang === 'zh-CN' ? '传感器在基础模式下已启动。' : 'Camera started in basic mode.'
                );
            } catch (err) {
                this._sayStatus(
                    this.currentLang === 'zh-CN' ? '无法访问摄像头，请检查权限。' : 'Camera access denied. Check permissions.'
                );
            }
        }
    }

    setupSpeechRecognition() {
        const SR = window.SpeechRecognition || window.webkitSpeechRecognition;
        if (!SR) {
            console.warn('Web Speech API not supported');
            return;
        }

        this.recognition = new SR();
        this.recognition.lang = this.currentLang;
        this.recognition.continuous = true;
        this.recognition.interimResults = true;
        this.recognition.maxAlternatives = 1;

        // Immediately yield to user, cancel TTS
        this.recognition.onspeechstart = () => {
            window.speechSynthesis.cancel();
            this.isUserSpeaking = true;
            this.isSpeaking = false;
            clearTimeout(this._speakTimer);
        };

        this.recognition.onspeechend = () => {
            this.isUserSpeaking = false;
        };

        this.recognition.onresult = (e) => {
            let interimTranscript = '';
            for (let i = e.resultIndex; i < e.results.length; ++i) {
                if (e.results[i].isFinal) {
                    this.radar.beep(660, 80, 0.04);
                    this._processCommand(e.results[i][0].transcript.trim());
                    return;
                } else {
                    interimTranscript += e.results[i][0].transcript;
                }
            }
            // Show real-time partial feedback in the UI
            if (interimTranscript) {
                this.instructionEl.placeholder = (this.currentLang === 'zh-CN' ? '正在听：' : 'Hearing: ') + interimTranscript;
            }
        };

        this.recognition.onerror = (e) => {
            if (e.error === 'network') {
                this.instructionEl.placeholder = "⚠️ 语音识别网络异常，正在重试...";
                this._sttRetryTime = 5000; // Cool down if network is shaky
            } else if (e.error !== 'no-speech' && e.error !== 'aborted') {
                console.warn('STT error:', e.error);
                this._sttRetryTime = 300;
            }
        };

        this.recognition.onend = () => {
            if (!this.isUserSpeaking) {
                setTimeout(() => this._startListening(true), this._sttRetryTime || 300);
            }
        };
    }

    // ─── Voice Interaction Management (Encapsulated) ──────────────────────────

    _beep(freq, duration = 80) {
        this.radar.beep(freq, duration, 0.4);
    }

    _startListening(isAutoRestart = false) {
        // Clear stuck flags if called manually
        if (!isAutoRestart) { this.isSpeaking = false; }

        if (this.isSpeaking) {
            console.log("Mic blocked by TTS.");
            return;
        }

        try {
            this.recognition.start();
            // VISUAL FEEDBACK: Let user know the mic is definitely ON
            this.instructionEl.placeholder = (this.currentLang === 'zh-CN' ? '🟢 正在监听，请下指令...' : '🟢 Listening, say something...');

            if (!this._isListeningLogical && !isAutoRestart) {
                this._isListeningLogical = true;
                this.radar.beep(750, 80, 0.4);
            }
        } catch (_) { }
    }

    _stopListening() {
        try { this.recognition.stop(); } catch (_) { }
    }

    _processCommand(text) {
        if (!text || this.isSpeaking) return;
        console.log('[NeuralSight] 用户指令:', text);
        this.radar.beep(550, 100, 0.3); // Commit Cue: "Boop"

        // --- 核心修复：立即更新 UI 状态 ---
        this.currentTarget = text; // 先假设这就是目标，让 UI 转起来
        this.instructionEl.textContent = (this.currentLang === 'zh-CN' ? '正在寻找：' : 'Searching: ') + text;
        this.instructionEl.placeholder = "已接收指令...";

        fetch('/api/think', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ text }),
        })
            .then(r => r.json())
            .then(data => { 
                console.log('[NeuralSight] /api/think 返回:',data);
                this._handleThinkResponse(data);
            })
            .catch(err => {
                console.error('Think API error:', err);
                this.radar.beep(300, 200, 0.4); // Error Cue: "Buzz"
            });
    }

    _handleThinkResponse(data) {
        console.log('[NeuralSight] handleThinkResponse:', data);
        switch (data.status) {
            case 'searching':
                this.currentTarget = data.target || '';
                this.speak(data.feedback);
                break;

            case 'stopped':
                this.currentTarget = '';
                this.radar.stop();
                this.speak(data.feedback);
                break;

            case 'config_change':
                // Language switch
                this.currentLang = data.lang === 'zh' ? 'zh-CN' : 'en-US';
                if (this.recognition) this.recognition.lang = this.currentLang;
                this.speak(data.feedback);
                break;

            case 'learning_mode':
                this.speak(data.feedback);
                setTimeout(() => this._captureForLearning(data.label), 3000);
                break;

            case 'uncertain':
                // Only ask for repeat if idle — never interrupt active guidance
                if (!this.currentTarget) {
                    this.speak(
                        this.currentLang === 'zh-CN'
                            ? '没有听清楚，请再说一次？'
                            : "Sorry, I didn't catch that. Please repeat."
                    );
                }
                break;

            case 'ignored':
            default:
                break;   // Silently discard
        }
    }

    // ─── Learning Mode ────────────────────────────────────────────────────────

    async _captureForLearning(label) {
        if (!this.videoEl.readyState || this.videoEl.readyState < 2) return;
        if (this._canvas.width !== this.videoEl.videoWidth) {
            this._canvas.width = this.videoEl.videoWidth || 640;
            this._canvas.height = this.videoEl.videoHeight || 480;
        }
        this._ctx2d.drawImage(this.videoEl, 0, 0, this._canvas.width, this._canvas.height);
        const blob = await new Promise(r => this._canvas.toBlob(r, 'image/jpeg', 0.85));
        const fd = new FormData();
        fd.append('file', blob);
        fd.append('label', label);
        this.radar.beep(1200, 150, 0.08);  // "Snapshot taken" sound
        fetch('/api/learn', { method: 'POST', body: fd })
            .then(r => r.json())
            .then(d => {
                this.speak(d.message);
                if (d.status === 'success') {
                    this.currentTarget = label;
                }
            })
            .catch(() => { });
    }

    // ─── Vision Inference Loop ────────────────────────────────────────────────

    async sendFrame() {
        if (!this.videoEl.videoWidth || this.isSending || !this.ws || this.ws.readyState !== WebSocket.OPEN) return;
        this.isSending = true;

        // UPGRADE: Increase internal inference width from 640 to 960 to solve the "messy pixel" issue.
        const scale = Math.min(1, 960 / this.videoEl.videoWidth);
        const inferW = Math.round(this.videoEl.videoWidth * scale) || 960;
        const inferH = Math.round(this.videoEl.videoHeight * scale) || 720;

        this._canvas.width = inferW;
        this._canvas.height = inferH;
        this._ctx2d.drawImage(this.videoEl, 0, 0, inferW, inferH);

        this._canvas.toBlob((blob) => {
            if (blob && this.ws.readyState === WebSocket.OPEN) {
                this.ws.send(blob);
            } else {
                this.isSending = false;
            }
        }, 'image/jpeg', 0.65);
    }

    _processVisionResult(data) {
        const { instruction, phase, distance_ratio, detections, hand_center } = data;
        this.phase = phase;

        // Update UI text only if there's a target (silence when idle)
        if (this.currentTarget && instruction) {
            this.instructionEl.textContent = instruction;
        } else if (!this.currentTarget) {
            this.instructionEl.textContent =
                this.currentLang === 'zh-CN' ? '等待您的指令…' : 'Awaiting your command…';
        }

        this._updateOverlay(detections, hand_center);
        this._updateRadar(phase, distance_ratio);
        this._updateHaptic(phase, distance_ratio);
        this._updateStats(distance_ratio, data);
        this._maybeSpeak(instruction, phase, distance_ratio);
    }

    _updateRadar(phase, distRatio) {
        if (this.currentTarget && phase === 'guiding' && distRatio > 0) {
            this.radar.startProximity(distRatio);
        } else {
            this.radar.stop();
        }
    }

    _updateHaptic(phase, distRatio) {
        if ('vibrate' in navigator && phase === 'guiding' && distRatio > 0.05) {
            const ms = Math.max(15, 120 - distRatio * 400);
            navigator.vibrate(ms);
        }
    }

    _updateStats(distRatio, data) {
        const tEl = document.getElementById('target_label');
        const dEl = document.getElementById('distance_ratio');
        if (tEl) tEl.textContent = this.currentTarget || '---';
        if (dEl) dEl.textContent = Math.round(distRatio * 100) + '%';
    }

    _maybeSpeak(text, phase, dist) {
        if (!text || !this.currentTarget) return;
        if (this.isUserSpeaking || this.isSpeaking) return;

        const now = Date.now();
        const cooldown = phase === 'guiding' ? (dist > 0.12 ? 1200 : 2500) : 6000;

        if (text !== this.lastInstruction || now - this.lastSpeakTime > cooldown) {
            this.speak(text);
            this.lastInstruction = text;
            this.lastSpeakTime = now;
        }
    }
    _resetAfterCompletion() {
        this.currentTarget = '';
        this.radar.stop();
        this.instructionEl.textContent =
            this.currentLang === 'zh-CN' ? '等待您的指令…' : 'Awaiting your command…';
        setTimeout(() => this._startListening(true), 700);
    }
    

    // ─── Canvas Overlay ───────────────────────────────────────────────────────

    _updateOverlay(detections, hand) {
        const canvas = this.overlayEl;
        const ctx = canvas.getContext('2d');
        // Users requested: "那些框都不要了" (remove all overlays)
        // Clean the entire visual interface for blind users.
        ctx.clearRect(0, 0, canvas.width, canvas.height);
    }

    // ─── Speech Output ────────────────────────────────────────────────────────

    speak(text) {
        if (!text || !window.speechSynthesis) return;

        // Stop mic BEFORE TTS starts — this is the key echo prevention step
        this.isSpeaking = true;
        this._stopListening();
        window.speechSynthesis.cancel();

        const u = new SpeechSynthesisUtterance(text);
        u.lang = this.currentLang;
        u.rate = 1.15;

        // 10s safety fallback
        this._speakTimer = setTimeout(() => {
            this.isSpeaking = false;
            if (this._pendingCommand) {
                const cmd = this._pendingCommand;
                this._pendingCommand = null;
                this._processCommand(cmd);
            }
            // Delay before restarting mic so room echo fades
            setTimeout(() => this._startListening(true), 700);
        }, 10000);

        u.onend = u.onerror = () => {
            this.isSpeaking = false;
            clearTimeout(this._speakTimer);
            if (this._pendingCommand) {
                const cmd = this._pendingCommand;
                this._pendingCommand = null;
                this._processCommand(cmd);
            }
            // 700ms delay: lets room acoustics settle before mic reopens
            setTimeout(() => this._startListening(true), 700);
        };

        window.speechSynthesis.speak(u);
    }

    speakThen(text, callback) {
        if (!window.speechSynthesis) { callback(); return; }

        // Stop mic BEFORE TTS starts
        this.isSpeaking = true;
        this._stopListening();

        const u = new SpeechSynthesisUtterance(text);
        u.lang = this.currentLang;

        this._speakTimer = setTimeout(() => {
            this.isSpeaking = false;
            if (this._pendingCommand) {
                const cmd = this._pendingCommand;
                this._pendingCommand = null;
                this._processCommand(cmd);
            }
            setTimeout(() => callback(), 700);
        }, 10000);

        u.onend = u.onerror = () => {
            this.isSpeaking = false;
            clearTimeout(this._speakTimer);
            if (this._pendingCommand) {
                const cmd = this._pendingCommand;
                this._pendingCommand = null;
                this._processCommand(cmd);
            }
            // Delay before starting to listen so acoustic echo fades
            setTimeout(() => callback(), 700);
        };
        window.speechSynthesis.speak(u);
    }

    _sayStatus(msg) {
        // Status messages do not block the guidance loop
        if (!this.isSpeaking) this.speak(msg);
    }
}

// ─── Bootstrap ────────────────────────────────────────────────────────────────
document.addEventListener('DOMContentLoaded', () => {
    window.app = new NeuralSightApp();
});