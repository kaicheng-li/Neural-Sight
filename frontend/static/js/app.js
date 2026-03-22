/**
 * Neural-Sight v3.0 — Production Frontend
 * Blind-First, Multilingual, Goal-Oriented AI Vision Assistant
 */

// ─── Audio Radar ─────────────────────────────────────────────────────────────
class AudioRadar {
    constructor() {
        this.ctx      = new (window.AudioContext || window.webkitAudioContext)();
        this.interval = null;
    }

    beep(freq = 880, duration = 50, vol = 0.05) {
        if (this.ctx.state === 'suspended') this.ctx.resume();
        const osc  = this.ctx.createOscillator();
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
        const freq       = 400 + areaRatio * 1800;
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
        this.videoEl       = document.getElementById('video');
        this.overlayEl     = document.getElementById('overlay');
        this.instructionEl = document.getElementById('instruction');

        // Reusable off-screen canvas
        this._canvas    = document.createElement('canvas');
        this._canvas.width  = 640;
        this._canvas.height = 480;
        this._ctx2d     = this._canvas.getContext('2d');

        this.radar         = new AudioRadar();
        this.isSending     = false;
        this.isSpeaking    = false;
        this.isUserSpeaking = false;
        this._isListeningLogical = false; // Tracks if voice interaction is active (vs auto-restart)
        this.currentTarget = '';       // Extracted noun from user command
        this.phase         = 'idle';
        this.currentLang   = 'zh-CN'; // Default: Chinese
        this.lastInstruction  = '';
        this.lastSpeakTime    = 0;
        this._speakTimer      = null;
        this._pendingCommand  = null;  // Buffer last command if TTS is busy

        this.init();
    }

    // ─── Initialisation ───────────────────────────────────────────────────────

    async init() {
        await this.setupCamera();
        this.setupSpeechRecognition();

        // Vision inference loop: unthrottled for real-time responsiveness (up to ~12 FPS local)
        setInterval(() => this.sendFrame(), 80);

        // Startup greeting — start listening only after TTS ends
        this.speakThen(
            this.currentLang === 'zh-CN'
                ? 'Neural Sight 已就绪。请告诉我您想找什么，例如：帮我找杯子。'
                : 'Neural Sight is ready. Tell me what to find, for example: find my cup.',
            () => this._startListening()
        );
    }

    async setupCamera() {
        const tryGet = async (constraints) => {
            const stream = await navigator.mediaDevices.getUserMedia(constraints);
            this.videoEl.srcObject = stream;
            await new Promise(r => { this.videoEl.onloadedmetadata = r; });
            // Only set canvas INTERNAL resolution to match camera native dims.
            // Display sizing is handled entirely by CSS (width:100% on the video element).
            this.overlayEl.width  = this.videoEl.videoWidth  || 640;
            this.overlayEl.height = this.videoEl.videoHeight || 480;
        };

        try {
            // First attempt: Request highest priority HD camera with NO audio
            // (Web Speech SR will manage its own audio streams)
            await tryGet({
                video: {
                    facingMode: 'environment',
                    width:  { ideal: 1280 },
                    height: { ideal: 720 }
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
        this.recognition.lang            = this.currentLang;
        this.recognition.continuous      = false;   // Segmented: fast commit, no 10s wait
        this.recognition.interimResults  = false;
        this.recognition.maxAlternatives = 1;

        // Immediately yield to user, cancel TTS
        this.recognition.onspeechstart = () => {
            window.speechSynthesis.cancel();
            this.isUserSpeaking = true;
            this.isSpeaking     = false;
            clearTimeout(this._speakTimer);
        };

        this.recognition.onspeechend = () => {
            this.isUserSpeaking = false;
        };

        this.recognition.onresult = (e) => {
            const result = e.results[e.results.length - 1];
            if (result.isFinal) {
                this.radar.beep(660, 80, 0.04); // Subtle "captured" tone
                this._processCommand(result[0].transcript.trim());
            }
        };

        this.recognition.onerror = (e) => {
            // 'no-speech' is normal — don't alert the user
            if (e.error !== 'no-speech' && e.error !== 'aborted') {
                console.warn('STT error:', e.error);
            }
        };

        // Auto-restart: creates the "always listening" feel without continuous=true
        this.recognition.onend = () => {
            if (!this.isUserSpeaking) {
                setTimeout(() => this._startListening(true), 300); // true = isAutoRestart
            }
        };
    }

    _startListening(isAutoRestart = false) {
        if (this.isSpeaking) return;   // Never listen while TTS is playing (prevents echo)
        try {
            this.recognition.start();
            if (!this._isListeningLogical && !isAutoRestart) {
                this._isListeningLogical = true;
                // Soft double beep to indicate "listening now" (only on logical transition)
                setTimeout(() => this.radar.beep(520, 80, 0.02), 0);
                setTimeout(() => this.radar.beep(650, 80, 0.02), 120);
            }
        } catch (_) {}
    }

    _stopListening() {
        try { this.recognition.stop(); } catch (_) {}
        if (this._isListeningLogical) {
            this._isListeningLogical = false;
            // Soft single descending beep to indicate "stopped listening"
            setTimeout(() => this.radar.beep(350, 100, 0.02), 0);
        }
    }

    // ─── Voice Command Processing ─────────────────────────────────────────────

    _processCommand(text) {
        if (!text) return;
        // If TTS is running, buffer the command and replay after it ends
        if (this.isSpeaking) {
            this._pendingCommand = text;
            return;
        }
        this._pendingCommand = null;

        this.instructionEl.textContent = (this.currentLang === 'zh-CN' ? '思考中：' : 'Thinking: ') + text;

        fetch('/api/think', {
            method:  'POST',
            headers: { 'Content-Type': 'application/json' },
            body:    JSON.stringify({ text }),
        })
        .then(r => r.json())
        .then(data => this._handleThinkResponse(data))
        .catch(err => {
            console.error('Think API error:', err);
            // Only tell the user if they are idle — don't spam during active navigation
            if (!this.currentTarget) {
                this._sayStatus(
                    this.currentLang === 'zh-CN'
                        ? '服务连接异常，请稍后再试。'
                        : 'Connection error. Please try again.'
                );
            }
        });
    }

    _handleThinkResponse(data) {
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
        const fd   = new FormData();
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
            .catch(() => {});
    }

    // ─── Vision Inference Loop ────────────────────────────────────────────────

    async sendFrame() {
        if (this.isSending || !this.videoEl.readyState || this.videoEl.readyState < 2) return;
        this.isSending = true;

        // Downscale inference frame to max 640px to ensure lighting-fast payload and YOLO decode
        const scale = Math.min(1, 640 / this.videoEl.videoWidth);
        const inferW = Math.round(this.videoEl.videoWidth * scale) || 640;
        const inferH = Math.round(this.videoEl.videoHeight * scale) || 480;

        if (this._canvas.width !== inferW) {
            this._canvas.width = inferW;
            this._canvas.height = inferH;
        }

        this._ctx2d.drawImage(this.videoEl, 0, 0, this._canvas.width, this._canvas.height);
        // Low JPEG quality (0.5) is perfect for YOLO & ensures network/b64 parsing adds <5ms delay
        const blob = await new Promise(r => this._canvas.toBlob(r, 'image/jpeg', 0.5));
        const fd   = new FormData();
        fd.append('file', blob);

        try {
            const res  = await fetch('/api/infer', { method: 'POST', body: fd });
            if (!res.ok) throw new Error(`HTTP ${res.status}`);
            const data = await res.json();
            this._processVisionResult(data);
        } catch (err) {
            console.error('Infer error:', err);
        } finally {
            this.isSending = false;
        }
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

        const now      = Date.now();
        const cooldown = phase === 'guiding' ? (dist > 0.12 ? 1200 : 2500) : 6000;

        if (text !== this.lastInstruction || now - this.lastSpeakTime > cooldown) {
            this.speak(text);
            this.lastInstruction = text;
            this.lastSpeakTime   = now;
        }
    }

    // ─── Canvas Overlay ───────────────────────────────────────────────────────

    _updateOverlay(detections, hand) {
        const canvas = this.overlayEl;
        const ctx    = canvas.getContext('2d');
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

        const u  = new SpeechSynthesisUtterance(text);
        u.lang   = this.currentLang;
        u.rate   = 1.15;

        // 10s safety fallback
        this._speakTimer = setTimeout(() => {
            this.isSpeaking = false;
            if (this._pendingCommand) {
                const cmd = this._pendingCommand;
                this._pendingCommand = null;
                this._processCommand(cmd);
            }
            // Delay before restarting mic so room echo fades
            setTimeout(() => this._startListening(), 700);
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
            setTimeout(() => this._startListening(), 700);
        };

        window.speechSynthesis.speak(u);
    }

    speakThen(text, callback) {
        if (!window.speechSynthesis) { callback(); return; }

        // Stop mic BEFORE TTS starts
        this.isSpeaking = true;
        this._stopListening();

        const u  = new SpeechSynthesisUtterance(text);
        u.lang   = this.currentLang;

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