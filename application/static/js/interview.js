let sessionId = null;
let mediaRecorder = null;
let audioChunks = [];
let isRecording = false;
let currentQuestionNum = 1;
let totalQuestions = 10;
let questionAudio = null;
let autoSkipTimer = null;
let inferenceTimeout = null;
let recordingStartTime = null;
let countdownInterval = null;
let recognition = null;
let currentTranscript = '';
let isProcessing = false; // <--- ADDED: Global lock to prevent race conditions

// Initialize speech recognition for real-time transcription
function initSpeechRecognition() {
    if ('webkitSpeechRecognition' in window) {
        recognition = new webkitSpeechRecognition();
        recognition.continuous = true;
        recognition.interimResults = true;
        recognition.lang = 'en-US';

        recognition.onresult = (event) => {
            let transcript = '';
            for (let i = 0; i < event.results.length; i++) {
                transcript += event.results[i][0].transcript;
            }

            currentTranscript = transcript;

            const liveTranscript = document.getElementById('liveTranscript');
            if (liveTranscript) {
                liveTranscript.innerHTML = `
                    🎤 Real-time: ${transcript || 'Speak into your microphone...'}
                    ${transcript ? '<br><small style="color: #4caf50;">✓ Recording...</small>' : ''}
                `;
            }
        };

        recognition.onerror = (event) => {
            console.error('Speech recognition error:', event.error);
            const liveTranscript = document.getElementById('liveTranscript');
            if (liveTranscript) {
                liveTranscript.innerHTML = '⚠️ Microphone error. Please check permissions.';
            }
        };

        recognition.onend = () => {
            if (isRecording && recognition) {
                recognition.start();
            }
        };
    }
}

function startCountdown(seconds) {
    let remaining = seconds;
    const countdownElement = document.getElementById('countdownTimer');
    if (!countdownElement) return;

    if (countdownInterval) clearInterval(countdownInterval);

    countdownInterval = setInterval(() => {
        if (remaining <= 0) {
            clearInterval(countdownInterval);
            countdownElement.innerHTML = '';
            return;
        }

        if (!isRecording && !audioChunks.length) {
            countdownElement.innerHTML = `⏰ Auto-skip in: ${remaining}s`;
            remaining--;
        } else {
            countdownElement.innerHTML = '';
            clearInterval(countdownInterval);
        }
    }, 1000);
}

function startInferenceTimer() {
    if (inferenceTimeout) clearTimeout(inferenceTimeout);
    if (countdownInterval) clearInterval(countdownInterval);

    startCountdown(80);

    inferenceTimeout = setTimeout(() => {
        if (!isRecording && audioChunks.length === 0) {
            console.log('Auto-skipping...');
            const liveTranscript = document.getElementById('liveTranscript');
            if (liveTranscript) liveTranscript.innerHTML = '⏰ No response. Auto-skipping...';
            if (countdownInterval) clearInterval(countdownInterval);
            const countdownTimer = document.getElementById('countdownTimer');
            if (countdownTimer) countdownTimer.innerHTML = '';
            skipQuestion(true);
        }
    }, 80000);
}

function updateProgress(current, total) {
    const percent = (current / total) * 100;
    const progressBar = document.getElementById('progressBar');
    const progressText = document.getElementById('progressText');

    if (progressBar) progressBar.style.width = `${percent}%`;
    if (progressText) progressText.textContent = `Question ${current} of ${total}`;
}

function showImmediateFeedback(score, feedback, isProbe) {
    let feedbackDiv = document.getElementById('immediate-feedback');
    if (!feedbackDiv) {
        feedbackDiv = document.createElement('div');
        feedbackDiv.id = 'immediate-feedback';
        feedbackDiv.style.cssText = 'background: #e3f2fd; padding: 15px; border-radius: 10px; margin: 10px 0; border-left: 4px solid #2196f3;';
        const transcriptionBox = document.querySelector('.transcription-box');
        if (transcriptionBox) {
            transcriptionBox.after(feedbackDiv);
        }
    }

    const scorePercent = Math.round(score * 100);
    const scoreColor = scorePercent >= 70 ? '#4caf50' : (scorePercent >= 40 ? '#ff9800' : '#f44336');

    feedbackDiv.innerHTML = `
        <strong>📊 Answer Evaluation</strong><br>
        <span style="color: ${scoreColor}; font-size: 24px; font-weight: bold;">${scorePercent}%</span><br>
        ${feedback}<br>
        ${isProbe ? '<small style="color: #ff9800;">🔍 This is a follow-up probe question</small>' : ''}
    `;
    feedbackDiv.style.display = 'block';

    setTimeout(() => {
        feedbackDiv.style.opacity = '0.5';
        setTimeout(() => {
            feedbackDiv.style.display = 'none';
            feedbackDiv.style.opacity = '1';
        }, 3000);
    }, 5000);
}

async function startInterview() {
    const selectedOption = document.querySelector('input[name="session_length"]:checked');
    if (selectedOption) {
        totalQuestions = parseInt(selectedOption.value);
    }

    const startBtn = document.querySelector('.btn-large');
    if (!startBtn) return;

    startBtn.textContent = 'Starting...';
    startBtn.disabled = true;

    const topic = "General";

    try {
        console.log('Starting interview with', totalQuestions, 'questions');

        const response = await fetch('/api/start', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                topic: topic,
                total_questions: totalQuestions
            })
        });

        const data = await response.json();
        console.log('Start response:', data);

        if (data.error) {
            alert(data.error);
            startBtn.textContent = '🚀 Start Interview';
            startBtn.disabled = false;
            return;
        }

        sessionId = data.session_id;
        currentQuestionNum = data.question_number;
        totalQuestions = data.total_questions;

        const setupPanel = document.getElementById('setupPanel');
        const interviewPanel = document.getElementById('interviewPanel');
        const questionText = document.getElementById('questionText');

        if (setupPanel) setupPanel.classList.add('hidden');
        if (interviewPanel) interviewPanel.classList.remove('hidden');
        if (questionText) questionText.textContent = data.question;

        updateProgress(currentQuestionNum, totalQuestions);

        questionAudio = document.getElementById('questionAudio');
        if (questionAudio && data.audio_url) {
            questionAudio.src = data.audio_url;
            questionAudio.play().catch(e => console.log('Auto-play blocked:', e));
        }

        initSpeechRecognition();
        startInferenceTimer();

    } catch (error) {
        console.error('Error starting interview:', error);
        alert('Failed to start interview: ' + error.message);
        startBtn.textContent = '🚀 Start Interview';
        startBtn.disabled = false;
    }
}

async function toggleRecording() {
    if (isProcessing) return; // <--- ADDED: Block clicks while backend is thinking

    if (isRecording) {
        isProcessing = true; // <--- ADDED: Set the lock
        stopRecordingAndSubmit();
    } else {
        if (inferenceTimeout) clearTimeout(inferenceTimeout);
        if (countdownInterval) clearInterval(countdownInterval);
        const countdownTimer = document.getElementById('countdownTimer');
        if (countdownTimer) countdownTimer.innerHTML = '';
        startRecording();
    }
}

async function startRecording() {
    try {
        currentTranscript = '';

        const stream = await navigator.mediaDevices.getUserMedia({
            audio: { echoCancellation: true, noiseSuppression: true, sampleRate: 16000 }
        });

        const mimeType = MediaRecorder.isTypeSupported('audio/webm') ? 'audio/webm' : 'audio/mp4';
        mediaRecorder = new MediaRecorder(stream, { mimeType: mimeType });
        audioChunks = [];
        recordingStartTime = Date.now();

        mediaRecorder.ondataavailable = (event) => {
            if (event.data.size > 0) {
                audioChunks.push(event.data);
            }
        };

        mediaRecorder.start(1000);
        isRecording = true;

        if (recognition) recognition.start();

        const recordBtn = document.getElementById('recordBtn');
        if (recordBtn) {
            recordBtn.textContent = '⏹️ Stop Recording';
            recordBtn.classList.add('recording');
        }

        const submitBtn = document.querySelector('.btn-submit');
        if (submitBtn) submitBtn.disabled = true;

        const liveTranscript = document.getElementById('liveTranscript');
        if (liveTranscript) liveTranscript.innerHTML = '🎙️ Recording your answer... Speak clearly.';

        if (autoSkipTimer) clearTimeout(autoSkipTimer);
        autoSkipTimer = setTimeout(() => {
            if (isRecording) stopRecordingAndSubmit();
        }, 60000);

    } catch (error) {
        console.error('Error starting recording:', error);
        alert('Please allow microphone access. Error: ' + error.message);
    }
}

function stopRecordingAndSubmit() {
    if (mediaRecorder && isRecording) {
        mediaRecorder.stop();
        isRecording = false;

        if (recognition) recognition.stop();
        if (autoSkipTimer) clearTimeout(autoSkipTimer);

        const recordBtn = document.getElementById('recordBtn');
        if (recordBtn) {
            recordBtn.textContent = '🎤 Start Recording';
            recordBtn.classList.remove('recording');
        }

        const submitBtn = document.querySelector('.btn-submit');
        if (submitBtn) submitBtn.disabled = false;

        if (mediaRecorder.stream) {
            mediaRecorder.stream.getTracks().forEach(track => track.stop());
        }

        mediaRecorder.onstop = async () => {
            if (audioChunks.length > 0) {
                const recordingDuration = (Date.now() - recordingStartTime) / 1000;
                console.log(`Recording duration: ${recordingDuration.toFixed(1)} seconds`);

                if (recordingDuration < 1.0) {
                    const liveTranscript = document.getElementById('liveTranscript');
                    if (liveTranscript) liveTranscript.innerHTML = '⚠️ Recording too short. Please speak longer.';
                    audioChunks = [];
                    currentTranscript = '';
                    isProcessing = false; // <--- ADDED: Release lock on short audio
                    startInferenceTimer();
                    return;
                }

                const liveTranscript = document.getElementById('liveTranscript');
                if (liveTranscript) liveTranscript.innerHTML = '⏳ Processing audio...';

                const audioBlob = new Blob(audioChunks, { type: 'audio/webm' });
                const wavBlob = await blobToWav(audioBlob);
                const audioFile = new File([wavBlob], 'answer.wav', { type: 'audio/wav' });
                await submitAnswer(audioFile);
            }
        };
    }
}

async function submitManually() {
    console.log('Submit manually called');
    console.log('isRecording:', isRecording);
    console.log('audioChunks length:', audioChunks.length);

    if (isProcessing) return; // <--- ADDED: Prevent double submission

    if (isRecording) {
        alert('Please stop recording first by clicking the Stop Recording button.');
        return;
    }

    if (audioChunks.length === 0) {
        alert('No audio recorded. Please record your answer first.');
        return;
    }

    const liveTranscript = document.getElementById('liveTranscript');
    if (liveTranscript) liveTranscript.innerHTML = '⏳ Processing audio...';

    const audioBlob = new Blob(audioChunks, { type: 'audio/webm' });
    const wavBlob = await blobToWav(audioBlob);
    const audioFile = new File([wavBlob], 'answer.wav', { type: 'audio/wav' });

    isProcessing = true; // <--- ADDED: Lock state
    await submitAnswer(audioFile);
}

async function blobToWav(blob) {
    try {
        const audioContext = new (window.AudioContext || window.webkitAudioContext)();
        const arrayBuffer = await blob.arrayBuffer();
        const audioBuffer = await audioContext.decodeAudioData(arrayBuffer);
        return audioBufferToWav(audioBuffer);
    } catch (error) {
        console.error('WAV conversion error:', error);
        return blob;
    }
}

function audioBufferToWav(buffer) {
    const numChannels = buffer.numberOfChannels;
    const sampleRate = buffer.sampleRate;
    const format = 1;
    const bitDepth = 16;

    const bytesPerSample = bitDepth / 8;
    const blockAlign = numChannels * bytesPerSample;
    const samples = buffer.getChannelData(0);
    const dataLength = samples.length * bytesPerSample;
    const bufferLength = 44 + dataLength;

    const arrayBuffer = new ArrayBuffer(bufferLength);
    const view = new DataView(arrayBuffer);

    writeString(view, 0, 'RIFF');
    view.setUint32(4, bufferLength - 8, true);
    writeString(view, 8, 'WAVE');
    writeString(view, 12, 'fmt ');
    view.setUint32(16, 16, true);
    view.setUint16(20, format, true);
    view.setUint16(22, numChannels, true);
    view.setUint32(24, sampleRate, true);
    view.setUint32(28, sampleRate * blockAlign, true);
    view.setUint16(32, blockAlign, true);
    view.setUint16(34, bitDepth, true);
    writeString(view, 36, 'data');
    view.setUint32(40, dataLength, true);

    let offset = 44;
    for (let i = 0; i < samples.length; i++) {
        const sample = Math.max(-1, Math.min(1, samples[i]));
        const value = sample < 0 ? sample * 0x8000 : sample * 0x7FFF;
        view.setInt16(offset, value, true);
        offset += 2;
    }

    return new Blob([arrayBuffer], { type: 'audio/wav' });
}

function writeString(view, offset, string) {
    for (let i = 0; i < string.length; i++) {
        view.setUint8(offset + i, string.charCodeAt(i));
    }
}

async function submitAnswer(audioFile) {
    const submitBtn = document.querySelector('.btn-submit');
    const questionText = document.getElementById('questionText').textContent; // <--- ADDED: Capture exact text!

    if (!submitBtn) {
        isProcessing = false;
        return;
    }

    const originalText = submitBtn.textContent;
    submitBtn.textContent = 'Processing...';
    submitBtn.disabled = true;

    const formData = new FormData();
    formData.append('session_id', sessionId);
    formData.append('audio_file', audioFile);
    formData.append('transcript', currentTranscript);
    formData.append('question_text', questionText); // <--- ADDED: Pass text to backend

    try {
        console.log('Submitting answer...');
        const response = await fetch('/api/submit', { method: 'POST', body: formData });

        // <--- ADDED: Frontend crash prevention logic
        if (!response.ok) {
            const errorText = await response.text();
            console.error('Server Crash Details:', errorText);
            throw new Error(`Server crashed (Status ${response.status}). Please check your Python terminal for the exact error.`);
        }

        const data = await response.json();
        console.log('Submit response:', data);

        // Show immediate feedback
        if (data.quality_score !== undefined) {
            showImmediateFeedback(data.quality_score, data.feedback, data.is_probe);
        }

        if (data.completed) {
            console.log('Interview completed!');
            submitBtn.textContent = 'Generating Report...';
            displayReport(data);
        } else if (data.next_question) {
            currentQuestionNum = data.question_number;
            document.getElementById('questionText').textContent = data.next_question;
            updateProgress(currentQuestionNum, data.total_questions);

            if (questionAudio && data.audio_url) {
                questionAudio.src = data.audio_url;
                questionAudio.play().catch(e => console.log('Auto-play blocked:', e));
            }

            const liveTranscript = document.getElementById('liveTranscript');
            if (liveTranscript) liveTranscript.innerHTML = 'Speak into your microphone...';
            audioChunks = [];
            currentTranscript = '';
            startInferenceTimer();
        }

    } catch (error) {
        console.error('Submit error:', error);
        alert('Failed to submit answer: ' + error.message);
    } finally {
        submitBtn.textContent = originalText;
        submitBtn.disabled = false;
        isProcessing = false; // <--- ADDED: Release lock on success OR failure!
    }
}

async function skipQuestion(isAutoSkip = false) {
    if (!sessionId) return;
    if (isProcessing) return; // <--- ADDED: Prevent skipping while processing

    isProcessing = true; // <--- ADDED: Lock state

    const skipBtn = document.querySelector('.btn-skip');
    if (!skipBtn) {
        isProcessing = false;
        return;
    }

    skipBtn.disabled = true;
    skipBtn.textContent = isAutoSkip ? 'Auto-skipping...' : 'Skipping...';

    try {
        console.log('Skipping question...');
        const response = await fetch('/api/skip', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ session_id: sessionId })
        });

        const data = await response.json();
        console.log('Skip response:', data);

        skipBtn.disabled = false;
        skipBtn.textContent = '⏭️ Skip Question';

        if (data.completed) {
            console.log('Interview completed after skip');
            displayReport(data);
        } else if (data.next_question) {
            console.log(`✅ Moving to question ${data.question_number}/${data.total_questions}`);

            currentQuestionNum = data.question_number;
            document.getElementById('questionText').textContent = data.next_question;
            updateProgress(currentQuestionNum, data.total_questions);

            if (questionAudio && data.audio_url) {
                questionAudio.src = data.audio_url;
                questionAudio.play().catch(e => console.log('Auto-play blocked:', e));
            }

            const liveTranscript = document.getElementById('liveTranscript');
            if (liveTranscript) {
                liveTranscript.innerHTML = '⏭️ Question skipped. Next question loaded.';
                setTimeout(() => {
                    liveTranscript.innerHTML = 'Speak into your microphone...';
                }, 2000);
            }

            audioChunks = [];
            currentTranscript = '';
            isRecording = false;
            startInferenceTimer();
        }

    } catch (error) {
        console.error('Skip error:', error);
        skipBtn.disabled = false;
        skipBtn.textContent = '⏭️ Skip Question';
        alert('Failed to skip question: ' + error.message);
    } finally {
        isProcessing = false; // <--- ADDED: Release lock when skip finishes
    }
}

async function generateReport() {
    try {
        console.log('Generating report...');
        const response = await fetch('/api/generate_report', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ session_id: sessionId })
        });

        const report = await response.json();
        console.log('Report received:', report);
        displayReport(report);

    } catch (error) {
        console.error('Report error:', error);
        alert('Failed to generate report');
    }
}

function downloadReport() {
    const reportContent = document.getElementById('reportContent');
    if (!reportContent) return;

    const reportData = {
        timestamp: new Date().toISOString(),
        session_id: sessionId,
        overall_confidence: document.querySelector('.overall-confidence')?.textContent || '',
        overall_accuracy: document.querySelector('.overall-accuracy')?.textContent || '',
        confident_count: document.querySelector('.confident .category-number')?.textContent || '0',
        neutral_count: document.querySelector('.neutral .category-number')?.textContent || '0',
        non_confident_count: document.querySelector('.non-confident .category-number')?.textContent || '0',
        correct_count: document.querySelector('.correct .category-number')?.textContent || '0',
        partial_count: document.querySelector('.partial .category-number')?.textContent || '0',
        needs_improvement_count: document.querySelector('.needs-improvement .category-number')?.textContent || '0',
        answers: []
    };

    const answerItems = document.querySelectorAll('.answer-item');
    answerItems.forEach((item, index) => {
        const question = item.querySelector('.answer-question')?.textContent || '';
        const confidenceTag = item.querySelector('.tag.confident, .tag.neutral, .tag.non_confident')?.textContent || '';
        const answer = item.querySelector('.answer-text')?.textContent || '';
        const feedback = item.querySelector('.feedback')?.textContent || '';

        reportData.answers.push({
            number: index + 1,
            question: question,
            confidence: confidenceTag,
            answer: answer,
            feedback: feedback
        });
    });

    const jsonStr = JSON.stringify(reportData, null, 2);
    const blob = new Blob([jsonStr], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `interview_report_${new Date().toISOString().slice(0, 19)}.json`;
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    URL.revokeObjectURL(url);

    alert('Report downloaded as JSON file!');
}

function drawConfidenceGraph(confidenceData) {
    const canvas = document.getElementById('confidenceChart');
    if (!canvas) {
        console.log('Canvas not found');
        return;
    }

    const ctx = canvas.getContext('2d');

    const labels = confidenceData.map(d => `Q${d.question}`);
    const confidentData = confidenceData.map(d => d.confidence >= 70 ? d.confidence : 0);
    const neutralData = confidenceData.map(d => (d.confidence >= 40 && d.confidence < 70) ? d.confidence : 0);
    const nonConfidentData = confidenceData.map(d => d.confidence < 40 ? d.confidence : 0);

    new Chart(ctx, {
        type: 'bar',
        data: {
            labels: labels,
            datasets: [
                {
                    label: 'Confident',
                    data: confidentData,
                    backgroundColor: 'rgba(76, 175, 80, 0.7)',
                    borderColor: '#4caf50',
                    borderWidth: 1
                },
                {
                    label: 'Neutral',
                    data: neutralData,
                    backgroundColor: 'rgba(255, 152, 0, 0.7)',
                    borderColor: '#ff9800',
                    borderWidth: 1
                },
                {
                    label: 'Non-Confident',
                    data: nonConfidentData,
                    backgroundColor: 'rgba(244, 67, 54, 0.7)',
                    borderColor: '#f44336',
                    borderWidth: 1
                }
            ]
        },
        options: {
            responsive: true,
            maintainAspectRatio: true,
            scales: {
                y: {
                    beginAtZero: true,
                    max: 100,
                    title: {
                        display: true,
                        text: 'Confidence Score (%)'
                    }
                },
                x: {
                    title: {
                        display: true,
                        text: 'Question Number'
                    }
                }
            },
            plugins: {
                legend: {
                    position: 'top',
                },
                tooltip: {
                    callbacks: {
                        label: function(context) {
                            let label = context.dataset.label || '';
                            if (label) {
                                label += ': ';
                            }
                            if (context.parsed.y !== null) {
                                label += context.parsed.y + '%';
                            }
                            return label;
                        }
                    }
                }
            }
        }
    });
}

function displayReport(report) {
    const interviewPanel = document.getElementById('interviewPanel');
    const reportPanel = document.getElementById('reportPanel');
    const reportContent = document.getElementById('reportContent');

    if (interviewPanel) interviewPanel.classList.add('hidden');
    if (reportPanel) reportPanel.classList.remove('hidden');

    if (!reportContent) return;

    let answersHtml = '';
    if (report.answers && report.answers.length > 0) {
        report.answers.forEach((answer, index) => {
            const confidencePercent = Math.round((answer.confidence_score || 0.5) * 100);

            let confidenceClass = 'neutral';
            if (confidencePercent >= 70) {
                confidenceClass = 'confident';
            } else if (confidencePercent < 40) {
                confidenceClass = 'non_confident';
            }

            const confidenceIcon = confidenceClass === 'confident' ? '💪' :
                                  confidenceClass === 'non_confident' ? '😰' : '🤔';

            const qualityPercent = Math.round((answer.quality_score || 0) * 100);
            const qualityClass = qualityPercent >= 70 ? 'correct' : (qualityPercent >= 40 ? 'partial' : 'needs-improvement');

            answersHtml += `
                <div class="answer-item">
                    <div class="answer-question"><strong>Q${index + 1}:</strong> ${escapeHtml(answer.question || '')}</div>
                    <div class="answer-meta">
                        <span class="tag ${confidenceClass}">${confidenceIcon} ${confidencePercent}% ${confidenceClass}</span>
                        <span class="tag ${qualityClass}">Quality: ${qualityPercent}%</span>
                    </div>
                    <div class="answer-text">
                        <strong>Your Answer:</strong><br>
                        ${escapeHtml(answer.transcript || '')}
                    </div>
                    <div class="feedback">
                        <strong>Feedback:</strong><br>
                        ${escapeHtml(answer.feedback || '')}
                    </div>
                </div>
            `;
        });
    } else {
        answersHtml = '<p>No answers recorded.</p>';
    }

    const totalQuestions = report.total_questions || 0;

    let confidentCount = 0;
    let neutralCount = 0;
    let nonConfidentCount = 0;

    if (report.answers) {
        report.answers.forEach(answer => {
            const pct = Math.round((answer.confidence_score || 0.5) * 100);
            if (pct >= 70) {
                confidentCount++;
            } else if (pct < 40) {
                nonConfidentCount++;
            } else {
                neutralCount++;
            }
        });
    }

    let correctCount = 0;
    let partialCount = 0;
    let needsImprovementCount = 0;

    if (report.answers) {
        report.answers.forEach(answer => {
            const pct = Math.round((answer.quality_score || 0) * 100);
            if (pct >= 70) {
                correctCount++;
            } else if (pct >= 40) {
                partialCount++;
            } else {
                needsImprovementCount++;
            }
        });
    }

    const avgConfidence = report.average_confidence_percent || 0;
    const avgAccuracy = report.average_similarity_percent || 0;

    reportContent.innerHTML = `
        <div class="report-dashboard" style="max-width: 1000px; margin: 0 auto; padding: 20px;">
            <div class="stats-cards" style="display: flex; flex-wrap: wrap; gap: 20px; margin-bottom: 30px;">
                <div class="confidence-card" style="flex: 1; min-width: 300px; background: white; padding: 20px; border-radius: 10px; box-shadow: 0 4px 6px rgba(0,0,0,0.1);">
                    <div class="card-title" style="font-weight: bold; margin-bottom: 15px;">🎯 Overall Confidence</div>
                    <div class="card-percentage" style="font-size: 36px; font-weight: bold; text-align: center; color: #2e6da4;">${avgConfidence}%</div>
                    <div class="card-stats" style="display: flex; justify-content: space-between; margin-top: 20px; text-align: center;">
                        <div class="stat-item">
                            <div class="stat-value" style="font-size: 20px; font-weight: bold; color: #4caf50;">${confidentCount}</div>
                            <div class="stat-label" style="font-size: 12px; color: #666;">Confident</div>
                        </div>
                        <div class="stat-item">
                            <div class="stat-value" style="font-size: 20px; font-weight: bold; color: #ff9800;">${neutralCount}</div>
                            <div class="stat-label" style="font-size: 12px; color: #666;">Neutral</div>
                        </div>
                        <div class="stat-item">
                            <div class="stat-value" style="font-size: 20px; font-weight: bold; color: #f44336;">${nonConfidentCount}</div>
                            <div class="stat-label" style="font-size: 12px; color: #666;">Low Confidence</div>
                        </div>
                    </div>
                </div>
                
                <div class="accuracy-card" style="flex: 1; min-width: 300px; background: white; padding: 20px; border-radius: 10px; box-shadow: 0 4px 6px rgba(0,0,0,0.1);">
                    <div class="card-title" style="font-weight: bold; margin-bottom: 15px;">📊 Overall Accuracy</div>
                    <div class="card-percentage" style="font-size: 36px; font-weight: bold; text-align: center; color: #2e6da4;">${avgAccuracy}%</div>
                    <div class="card-stats" style="display: flex; justify-content: space-between; margin-top: 20px; text-align: center;">
                        <div class="stat-item">
                            <div class="stat-value" style="font-size: 20px; font-weight: bold; color: #4caf50;">${correctCount}</div>
                            <div class="stat-label" style="font-size: 12px; color: #666;">Correct</div>
                        </div>
                        <div class="stat-item">
                            <div class="stat-value" style="font-size: 20px; font-weight: bold; color: #ff9800;">${partialCount}</div>
                            <div class="stat-label" style="font-size: 12px; color: #666;">Partial</div>
                        </div>
                        <div class="stat-item">
                            <div class="stat-value" style="font-size: 20px; font-weight: bold; color: #f44336;">${needsImprovementCount}</div>
                            <div class="stat-label" style="font-size: 12px; color: #666;">Needs Improvement</div>
                        </div>
                    </div>
                </div>
            </div>
            
            <div class="categories" style="display: flex; flex-wrap: wrap; gap: 15px; margin-bottom: 20px;">
                <div class="category confident" style="flex: 1; min-width: 150px; padding: 15px; border-radius: 8px; text-align: center; color: white; background: #4caf50;">
                    <div class="category-number" style="font-size: 24px; font-weight: bold;">${confidentCount}</div>
                    <div class="category-label">Confident Answers</div>
                </div>
                <div class="category neutral" style="flex: 1; min-width: 150px; padding: 15px; border-radius: 8px; text-align: center; color: white; background: #ff9800;">
                    <div class="category-number" style="font-size: 24px; font-weight: bold;">${neutralCount}</div>
                    <div class="category-label">Neutral Answers</div>
                </div>
                <div class="category non-confident" style="flex: 1; min-width: 150px; padding: 15px; border-radius: 8px; text-align: center; color: white; background: #f44336;">
                    <div class="category-number" style="font-size: 24px; font-weight: bold;">${nonConfidentCount}</div>
                    <div class="category-label">Low Confidence</div>
                </div>
            </div>
            
            <div class="categories" style="display: flex; flex-wrap: wrap; gap: 15px; margin-bottom: 30px;">
                <div class="category confident" style="flex: 1; min-width: 150px; padding: 15px; border-radius: 8px; text-align: center; color: white; background: linear-gradient(135deg, #4caf50, #45a049);">
                    <div class="category-number" style="font-size: 24px; font-weight: bold;">${correctCount}</div>
                    <div class="category-label">Correct Answers</div>
                </div>
                <div class="category neutral" style="flex: 1; min-width: 150px; padding: 15px; border-radius: 8px; text-align: center; color: white; background: linear-gradient(135deg, #ff9800, #f57c00);">
                    <div class="category-number" style="font-size: 24px; font-weight: bold;">${partialCount}</div>
                    <div class="category-label">Partially Correct</div>
                </div>
                <div class="category non-confident" style="flex: 1; min-width: 150px; padding: 15px; border-radius: 8px; text-align: center; color: white; background: linear-gradient(135deg, #f44336, #d32f2f);">
                    <div class="category-number" style="font-size: 24px; font-weight: bold;">${needsImprovementCount}</div>
                    <div class="category-label">Needs Improvement</div>
                </div>
            </div>
            
            <div class="chart-container" style="position: relative; width: 100%; max-width: 800px; margin: 0 auto 40px auto; background: white; padding: 20px; border-radius: 10px; box-shadow: 0 4px 6px rgba(0,0,0,0.1);">
                <div class="chart-title" style="font-weight: bold; margin-bottom: 20px; text-align: center;">📈 Confidence Trend Across Questions</div>
                <canvas id="confidenceChart"></canvas>
                <div class="graph-legend" style="text-align: center; margin-top: 15px; font-size: 14px;">
                    <span style="color:#4caf50;">●</span> Confident (70-100%) &nbsp;
                    <span style="color:#ff9800;">●</span> Neutral (60-70%) &nbsp;
                    <span style="color:#f44336;">●</span> Non-Confident (0-60%)
                </div>
            </div>
            
            <h3 style="margin-top: 30px; border-bottom: 2px solid #2e6da4; padding-bottom: 10px;">📝 Detailed Answer Analysis</h3>
            <div class="answers-list" style="margin-top: 20px;">
                ${answersHtml}
            </div>
            
            <div class="recommendations" style="margin-top: 30px; padding: 20px; background: white; border-radius: 10px; box-shadow: 0 4px 6px rgba(0,0,0,0.1);">
                <h4 style="color: #2e6da4; margin-top: 0;">💡 Personalized Recommendations</h4>
                <ul style="line-height: 1.6;">
                    ${avgConfidence < 50 ? '<li>🎯 Practice speaking with more confidence. Record yourself and listen back.</li>' : 
                      avgConfidence < 70 ? '<li>👍 Good confidence! Try to maintain it throughout all answers.</li>' : 
                      '<li>🌟 Excellent confidence level! Keep up the great work.</li>'}
                    ${avgAccuracy < 50 ? '<li>📚 Review the technical concepts. Focus on providing complete answers.</li>' :
                      avgAccuracy < 70 ? '<li>💡 Good understanding! Add more details and examples to your answers.</li>' : 
                      '<li>✨ Great answers! You have strong knowledge of the subject.</li>'}
                    ${report.skipped_count > 0 ? `<li>⏭️ You skipped ${report.skipped_count} question(s). Next time, try to attempt all questions.</li>` : ''}
                    ${report.probes_count > 0 ? `<li>🔍 The system asked ${report.probes_count} follow-up probes. Review those topics to strengthen your knowledge.</li>` : ''}
                </ul>
            </div>
            
            <div class="next-steps" style="margin-top: 20px; padding: 20px; background: #e8f5e9; border-radius: 10px; border-left: 5px solid #4caf50;">
                <h4 style="margin-top: 0; color: #2e7d32;">🎯 Next Steps</h4>
                <ul style="margin-left: 20px; line-height: 1.6;">
                    <li>Review your answers above and compare with the feedback provided</li>
                    <li>Practice the questions you struggled with</li>
                    <li>Record yourself again and track your confidence improvement</li>
                    <li>Focus on speaking clearly and maintaining steady pace</li>
                </ul>
            </div>
        </div>
    `;

    // Draw the chart
    if (report.confidence_data && report.confidence_data.length > 0) {
        setTimeout(() => {
            drawConfidenceGraph(report.confidence_data);
        }, 100);
    }

    window.scrollTo(0, 0);
}

function escapeHtml(text) {
    if (!text) return '';
    const div = document.createElement('div');
    div.textContent = text;
    return div.innerHTML;
}

window.addEventListener('beforeunload', () => {
    if (inferenceTimeout) clearTimeout(inferenceTimeout);
    if (autoSkipTimer) clearTimeout(autoSkipTimer);
    if (countdownInterval) clearInterval(countdownInterval);
    if (recognition) recognition.stop();
});