class AudioRecorder {
    constructor() {
        this.mediaRecorder = null;
        this.audioChunks = [];
        this.stream = null;
        this.isRecording = false;
        this.recordingStartTime = null;
        this.timerInterval = null;
        this.audioContext = null;
        this.analyser = null;
        this.canvas = null;
    }

    async initialize() {
        try {
            this.stream = await navigator.mediaDevices.getUserMedia({ audio: true });
            this.mediaRecorder = new MediaRecorder(this.stream);
            
            // Setup audio analysis for visualization
            this.audioContext = new (window.AudioContext || window.webkitAudioContext)();
            this.analyser = this.audioContext.createAnalyser();
            const source = this.audioContext.createMediaStreamSource(this.stream);
            source.connect(this.analyser);
            this.analyser.fftSize = 256;
            
            this.setupEventHandlers();
            return true;
        } catch (error) {
            console.error('Error initializing recorder:', error);
            return false;
        }
    }

    setupEventHandlers() {
        this.mediaRecorder.ondataavailable = (event) => {
            this.audioChunks.push(event.data);
        };

        this.mediaRecorder.onstop = async () => {
            const audioBlob = new Blob(this.audioChunks, { type: 'audio/wav' });
            this.audioChunks = [];
            
            // Send to server for processing
            await this.sendAudioToServer(audioBlob);
        };
    }

    startRecording() {
        if (this.mediaRecorder && this.mediaRecorder.state === 'inactive') {
            this.audioChunks = [];
            this.mediaRecorder.start();
            this.isRecording = true;
            this.recordingStartTime = Date.now();
            this.startTimer();
            this.startVisualization();
        }
    }

    stopRecording() {
        if (this.mediaRecorder && this.mediaRecorder.state === 'recording') {
            this.mediaRecorder.stop();
            this.isRecording = false;
            this.stopTimer();
            this.stopVisualization();
        }
    }

    startTimer() {
        const timerDisplay = document.getElementById('timerDisplay');
        this.timerInterval = setInterval(() => {
            if (this.recordingStartTime) {
                const elapsed = Math.floor((Date.now() - this.recordingStartTime) / 1000);
                const minutes = Math.floor(elapsed / 60).toString().padStart(2, '0');
                const seconds = (elapsed % 60).toString().padStart(2, '0');
                timerDisplay.textContent = `${minutes}:${seconds}`;
            }
        }, 1000);
    }

    stopTimer() {
        clearInterval(this.timerInterval);
    }

    startVisualization() {
        const canvas = document.getElementById('audioCanvas');
        if (!canvas) return;
        
        const canvasCtx = canvas.getContext('2d');
        const analyser = this.analyser;
        const bufferLength = analyser.frequencyBinCount;
        const dataArray = new Uint8Array(bufferLength);

        const draw = () => {
            if (!this.isRecording) return;
            
            requestAnimationFrame(draw);
            analyser.getByteFrequencyData(dataArray);
            
            canvasCtx.fillStyle = '#2d3748';
            canvasCtx.fillRect(0, 0, canvas.width, canvas.height);
            
            const barWidth = (canvas.width / bufferLength) * 2.5;
            let barHeight;
            let x = 0;
            
            for (let i = 0; i < bufferLength; i++) {
                barHeight = dataArray[i] / 2;
                
                canvasCtx.fillStyle = `rgb(${barHeight + 100}, 50, 150)`;
                canvasCtx.fillRect(x, canvas.height - barHeight, barWidth, barHeight);
                
                x += barWidth + 1;
            }
        };
        
        draw();
    }

    stopVisualization() {
        const canvas = document.getElementById('audioCanvas');
        if (canvas) {
            const canvasCtx = canvas.getContext('2d');
            canvasCtx.fillStyle = '#2d3748';
            canvasCtx.fillRect(0, 0, canvas.width, canvas.height);
        }
    }

    async sendAudioToServer(audioBlob) {
        const formData = new FormData();
        formData.append('audio', audioBlob);
        formData.append('question_id', window.currentQuestionIndex);
        formData.append('session_id', window.sessionId);

        try {
            const response = await fetch('/process_answer', {
                method: 'POST',
                body: formData
            });
            
            const result = await response.json();
            
            // Update UI with results
            document.getElementById('emotionDisplay').textContent = result.emotion;
            document.getElementById('confidenceScore').textContent = 
                `${Math.round(result.confidence * 100)}%`;
            
            // Show feedback
            this.displayFeedback(result);
            
            // Enable next button
            document.getElementById('nextBtn').style.display = 'block';
            
        } catch (error) {
            console.error('Error sending audio:', error);
        }
    }

    displayFeedback(result) {
        const feedbackArea = document.getElementById('feedbackArea');
        feedbackArea.innerHTML = `
            <h3>Answer Analysis</h3>
            <p><strong>Transcript:</strong> ${result.transcript}</p>
            <p><strong>Score:</strong> ${result.score}/10</p>
            <p><strong>Emotion:</strong> ${result.emotion}</p>
            <p><strong>Feedback:</strong> ${result.feedback}</p>
        `;
    }
}

// Create global instance
const audioRecorder = new AudioRecorder();