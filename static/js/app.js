const textBox = document.getElementById('symptom-text');
const statusBox = document.getElementById('status');
const results = document.getElementById('results');

function setStatus(message) {
  statusBox.textContent = message || '';
}

function renderList(id, items, emptyText) {
  const list = document.getElementById(id);
  list.replaceChildren();
  const values = items && items.length ? items : [emptyText];
  values.forEach((item) => {
    const li = document.createElement('li');
    li.textContent = item.replaceAll('_', ' ');
    list.appendChild(li);
  });
}

async function predict() {
  setStatus('Extracting symptoms…');
  results.classList.add('hidden');
  try {
    const response = await fetch('/api/predict', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ text: textBox.value }),
    });
    const data = await response.json();
    if (!response.ok) {
      setStatus(data.error || 'Prediction failed.');
      renderList('recognised-list', data.recognised_symptoms, 'None recognised');
      renderList('negated-list', data.negated_symptoms, 'None');
      document.getElementById('prediction-list').replaceChildren();
      results.classList.remove('hidden');
      return;
    }
    renderList('recognised-list', data.recognised_symptoms, 'None recognised');
    renderList('negated-list', data.negated_symptoms, 'None');
    const predictionList = document.getElementById('prediction-list');
    predictionList.replaceChildren();
    data.predictions.forEach((prediction) => {
      const li = document.createElement('li');
      li.textContent = `${prediction.condition} — model score ${prediction.model_score.toFixed(3)}`;
      predictionList.appendChild(li);
    });
    results.classList.remove('hidden');
    setStatus('');
  } catch (error) {
    setStatus('Could not reach the app server. Please try again.');
  }
}

document.getElementById('predict-button').addEventListener('click', predict);
document.getElementById('example-button').addEventListener('click', () => {
  textBox.value = 'I have itching and a skin rash, but no fever.';
  textBox.focus();
});

async function transcribeBlob(blob, filename) {
  setStatus('Transcribing audio…');
  const form = new FormData();
  form.append('audio', blob, filename);
  try {
    const response = await fetch('/api/transcribe', { method: 'POST', body: form });
    const data = await response.json();
    if (!response.ok) {
      setStatus(data.error || 'Transcription failed.');
      return;
    }
    textBox.value = data.transcript;
    setStatus('Transcript added. Review it before ranking conditions.');
    textBox.focus();
  } catch (error) {
    setStatus('Could not reach the transcription endpoint.');
  }
}

let mediaRecorder = null;
let audioChunks = [];
let mediaStream = null;
const recordButton = document.getElementById('record-button');
const stopButton = document.getElementById('stop-button');

recordButton.addEventListener('click', async () => {
  if (!navigator.mediaDevices || !window.MediaRecorder) {
    setStatus('Browser recording is not supported here. Upload audio or type instead.');
    return;
  }
  try {
    mediaStream = await navigator.mediaDevices.getUserMedia({ audio: true });
    audioChunks = [];
    mediaRecorder = new MediaRecorder(mediaStream);
    mediaRecorder.addEventListener('dataavailable', (event) => {
      if (event.data.size > 0) audioChunks.push(event.data);
    });
    mediaRecorder.addEventListener('stop', async () => {
      mediaStream.getTracks().forEach((track) => track.stop());
      const blob = new Blob(audioChunks, { type: mediaRecorder.mimeType || 'audio/webm' });
      await transcribeBlob(blob, 'recording.webm');
    });
    mediaRecorder.start();
    recordButton.disabled = true;
    stopButton.disabled = false;
    setStatus('Recording…');
  } catch (error) {
    setStatus('Microphone permission was not granted. Upload audio or type instead.');
  }
});

stopButton.addEventListener('click', () => {
  if (mediaRecorder && mediaRecorder.state !== 'inactive') mediaRecorder.stop();
  recordButton.disabled = false;
  stopButton.disabled = true;
});

document.getElementById('upload-button').addEventListener('click', async () => {
  const input = document.getElementById('audio-file');
  if (!input.files.length) {
    setStatus('Choose an audio file first.');
    return;
  }
  await transcribeBlob(input.files[0], input.files[0].name);
});
