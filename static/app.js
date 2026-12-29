const dropZone = document.getElementById("dropZone");
const audioFileInput = document.getElementById("audioFileInput");
const selectedFileInfo = document.getElementById("selectedFileInfo");
const thresholdSlider = document.getElementById("thresholdSlider");
const thresholdValue = document.getElementById("thresholdValue");
const hideLowConfToggle = document.getElementById("hideLowConfToggle");
const transcribeBtn = document.getElementById("transcribeBtn");

const progressBarWrap = document.getElementById("progressBarWrap");
const progressText = document.getElementById("progressText");
const errorBanner = document.getElementById("errorBanner");

const playerCard = document.getElementById("playerCard");
const audioPlayer = document.getElementById("audioPlayer");
const playPauseBtn = document.getElementById("playPauseBtn");
const seekSlider = document.getElementById("seekSlider");
const currentTimeEl = document.getElementById("currentTime");
const totalTimeEl = document.getElementById("totalTime");
const speedSelect = document.getElementById("speedSelect");

const transcriptCard = document.getElementById("transcriptCard");
const metaStats = document.getElementById("metaStats");
const transcriptParagraph = document.getElementById("transcriptParagraph");

const copyTextBtn = document.getElementById("copyTextBtn");
const downloadTxtBtn = document.getElementById("downloadTxtBtn");
const downloadSrtBtn = document.getElementById("downloadSrtBtn");
const downloadJsonBtn = document.getElementById("downloadJsonBtn");

let selectedFile = null;
let audioObjectUrl = null;
let lastResult = null;
let transcriptionController = null;
let transcriptionRequestId = 0;
let activeWordId = -1;
let wordEls = [];
let rafId = null;

function formatTime(seconds) {
  if (!Number.isFinite(seconds) || seconds < 0) return "00:00";
  const mins = Math.floor(seconds / 60);
  const secs = Math.floor(seconds % 60);
  return `${String(mins).padStart(2, "0")}:${String(secs).padStart(2, "0")}`;
}

function setBanner(el, msg) {
  if (!msg) {
    el.classList.add("hidden");
    el.textContent = "";
  } else {
    el.textContent = msg;
    el.classList.remove("hidden");
  }
}

function clearPreviousSelection() {
  // Stop the old request and prevent its late response replacing the new file's UI.
  transcriptionRequestId += 1;
  transcriptionController?.abort();
  transcriptionController = null;

  lastResult = null;
  wordEls = [];
  activeWordId = -1;
  transcriptParagraph.replaceChildren();
  transcriptCard.classList.add("hidden");
  setBanner(errorBanner, "");
  progressBarWrap.classList.add("hidden");

  audioPlayer.pause();
  audioPlayer.removeAttribute("src");
  audioPlayer.load();
  if (audioObjectUrl) URL.revokeObjectURL(audioObjectUrl);
  audioObjectUrl = null;
  playerCard.classList.add("hidden");
}

function handleFileSelection(file) {
  if (!file) return;
  clearPreviousSelection();
  selectedFile = file;
  const mb = (file.size / (1024 * 1024)).toFixed(2);
  selectedFileInfo.textContent = `Selected: ${file.name} (${mb} MB)`;
  transcribeBtn.disabled = false;

  if (audioObjectUrl) URL.revokeObjectURL(audioObjectUrl);
  audioObjectUrl = URL.createObjectURL(file);
  audioPlayer.src = audioObjectUrl;
  audioPlayer.playbackRate = Number(speedSelect.value);
  playerCard.classList.remove("hidden");
  playPauseBtn.textContent = "▶ Play";

  runTranscription();
}

dropZone.addEventListener("click", () => audioFileInput.click());
dropZone.addEventListener("keydown", (e) => {
  if (e.key === "Enter" || e.key === " ") {
    e.preventDefault();
    audioFileInput.click();
  }
});

audioFileInput.addEventListener("change", (e) => {
  const file = e.target.files?.[0];
  // Let the same file be selected again after it has been replaced.
  e.target.value = "";
  if (file) handleFileSelection(file);
});

dropZone.addEventListener("dragover", (e) => {
  e.preventDefault();
  dropZone.classList.add("dragover");
});

dropZone.addEventListener("dragleave", () => {
  dropZone.classList.remove("dragover");
});

dropZone.addEventListener("drop", (e) => {
  e.preventDefault();
  dropZone.classList.remove("dragover");
  if (e.dataTransfer.files?.[0]) handleFileSelection(e.dataTransfer.files[0]);
});

async function runTranscription() {
  if (!selectedFile) return;

  transcriptionController?.abort();
  const controller = new AbortController();
  transcriptionController = controller;
  const requestId = ++transcriptionRequestId;

  const threshold = Number(thresholdSlider.value);

  setBanner(errorBanner, "");
  progressBarWrap.classList.remove("hidden");
  progressText.textContent = "Transcribing with v6-ultra-pro...";
  transcribeBtn.disabled = true;

  const formData = new FormData();
  formData.append("file", selectedFile);
  formData.append("confidence_threshold", String(threshold));

  try {
    const res = await fetch("/api/v1/transcribe", {
      method: "POST",
      body: formData,
      signal: controller.signal,
    });
    const responseBody = await res.text();
    let data = {};
    if (responseBody.trim()) {
      try {
        data = JSON.parse(responseBody);
      } catch {
        const detail = responseBody.replace(/<[^>]*>/g, " ").replace(/\s+/g, " ").trim().slice(0, 240);
        throw new Error(`Server returned an unreadable response (HTTP ${res.status})${detail ? `: ${detail}` : ". Check the Render service logs."}`);
      }
    } else {
      throw new Error(`Server returned an empty response (HTTP ${res.status}). Check the Render service logs for a crash or restart.`);
    }
    if (!res.ok) {
      throw new Error(data.detail || `Request failed (${res.status})`);
    }

    if (requestId === transcriptionRequestId) {
      lastResult = data;
      renderParagraph(data);
    }
  } catch (err) {
    if (err.name !== "AbortError" && requestId === transcriptionRequestId) {
      setBanner(errorBanner, err.message || "Transcription failed.");
    }
  } finally {
    if (requestId === transcriptionRequestId) {
      progressBarWrap.classList.add("hidden");
      transcribeBtn.disabled = false;
      transcriptionController = null;
    }
  }
}

transcribeBtn.addEventListener("click", runTranscription);

thresholdSlider.addEventListener("input", () => {
  const val = Number(thresholdSlider.value);
  thresholdValue.textContent = `${Math.round(val * 100)}%`;
  applyConfidenceFilter();
});

hideLowConfToggle.addEventListener("change", applyConfidenceFilter);

function getActiveText() {
  if (!lastResult || !lastResult.words) return "";
  const threshold = Number(thresholdSlider.value);
  return lastResult.words
    .filter((w) => (w.confidence ?? 1) >= threshold)
    .map((w) => w.word)
    .join(" ");
}

function applyConfidenceFilter() {
  if (!lastResult || !lastResult.words) return;
  const threshold = Number(thresholdSlider.value);
  const hideLow = hideLowConfToggle.checked;
  let visibleCount = 0;

  lastResult.words.forEach((w, idx) => {
    const el = wordEls[idx];
    if (!el) return;
    const ok = (w.confidence ?? 1) >= threshold;
    if (ok) {
      visibleCount++;
      el.classList.remove("low-conf", "hidden-word");
    } else if (hideLow) {
      el.classList.add("hidden-word");
      el.classList.remove("low-conf");
    } else {
      el.classList.remove("hidden-word");
      el.classList.add("low-conf");
    }
  });

  const shortModel = lastResult.model
    .replace("whisper-tiny-hindi-lora-", "")
    .replace("whisper-tiny-hinglish-lora-", "");
  metaStats.textContent = `Model: ${shortModel} • Audio: ${lastResult.audio_duration_s}s • Processed in ${lastResult.processing_time_s}s • ${visibleCount}/${lastResult.words.length} words (≥ ${Math.round(threshold * 100)}%)`;
}

function renderParagraph(data) {
  transcriptCard.classList.remove("hidden");
  const words = data.words || [];

  transcriptParagraph.innerHTML = "";
  wordEls = [];
  activeWordId = -1;

  if (!words.length) {
    metaStats.textContent = `Model: ${data.model} • Audio: ${data.audio_duration_s}s • Processed in ${data.processing_time_s}s • 0 words`;
    transcriptParagraph.innerHTML = `<span class="file-info">No speech detected.</span>`;
    return;
  }

  const frag = document.createDocumentFragment();
  words.forEach((w, idx) => {
    const span = document.createElement("span");
    span.className = "word-token";
    span.dataset.id = String(w.id);
    span.textContent = w.word;
    const confPct = Math.round((w.confidence ?? 1) * 100);
    span.title = `${formatTime(w.start)} → ${formatTime(w.end)} • Confidence: ${confPct}%`;

    span.addEventListener("click", () => {
      audioPlayer.currentTime = w.start;
      if (audioPlayer.paused) {
        audioPlayer.play();
      }
      syncWordHighlight(w.start);
    });

    wordEls.push(span);
    frag.appendChild(span);
    if (idx < words.length - 1) {
      frag.appendChild(document.createTextNode(" "));
    }
  });

  transcriptParagraph.appendChild(frag);
  applyConfidenceFilter();
}

function syncWordHighlight(now) {
  if (!lastResult || !lastResult.words || !lastResult.words.length) return;
  const words = lastResult.words;

  let matchIdx = -1;
  for (let i = 0; i < words.length; i++) {
    if (wordEls[i]?.classList.contains("hidden-word")) continue;
    if (now >= words[i].start && now <= words[i].end) {
      matchIdx = i;
      break;
    }
  }

  if (matchIdx === activeWordId) return;

  if (activeWordId !== -1 && wordEls[activeWordId]) {
    wordEls[activeWordId].classList.remove("active");
  }

  for (let i = 0; i < wordEls.length; i++) {
    if (words[i].end < now) {
      wordEls[i].classList.add("spoken");
    } else {
      wordEls[i].classList.remove("spoken");
    }
  }

  activeWordId = matchIdx;
  if (activeWordId !== -1 && wordEls[activeWordId]) {
    const el = wordEls[activeWordId];
    el.classList.remove("spoken");
    el.classList.add("active");
    el.scrollIntoView({ behavior: "smooth", block: "nearest" });
  }
}

function tickPlayback() {
  currentTimeEl.textContent = formatTime(audioPlayer.currentTime);
  if (audioPlayer.duration) {
    seekSlider.value = String(audioPlayer.currentTime);
  }
  syncWordHighlight(audioPlayer.currentTime);
  if (!audioPlayer.paused && !audioPlayer.ended) {
    rafId = requestAnimationFrame(tickPlayback);
  }
}

playPauseBtn.addEventListener("click", () => {
  if (!audioPlayer.src) return;
  if (audioPlayer.paused) {
    audioPlayer.play();
  } else {
    audioPlayer.pause();
  }
});

audioPlayer.addEventListener("loadedmetadata", () => {
  seekSlider.max = String(audioPlayer.duration || 0);
  totalTimeEl.textContent = formatTime(audioPlayer.duration);
});

audioPlayer.addEventListener("play", () => {
  playPauseBtn.textContent = "⏸ Pause";
  cancelAnimationFrame(rafId);
  rafId = requestAnimationFrame(tickPlayback);
});

audioPlayer.addEventListener("pause", () => {
  playPauseBtn.textContent = "▶ Play";
  cancelAnimationFrame(rafId);
});

audioPlayer.addEventListener("ended", () => {
  playPauseBtn.textContent = "▶ Play";
  cancelAnimationFrame(rafId);
  syncWordHighlight(audioPlayer.duration || 0);
});

audioPlayer.addEventListener("timeupdate", () => {
  currentTimeEl.textContent = formatTime(audioPlayer.currentTime);
  seekSlider.value = String(audioPlayer.currentTime);
  syncWordHighlight(audioPlayer.currentTime);
});

seekSlider.addEventListener("input", () => {
  const t = Number(seekSlider.value);
  audioPlayer.currentTime = t;
  currentTimeEl.textContent = formatTime(t);
  syncWordHighlight(t);
});

speedSelect.addEventListener("change", () => {
  audioPlayer.playbackRate = Number(speedSelect.value);
});

function downloadBlob(content, filename, mime) {
  const blob = new Blob([content], { type: mime });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  a.click();
  URL.revokeObjectURL(url);
}

copyTextBtn.addEventListener("click", async () => {
  if (!lastResult) return;
  await navigator.clipboard.writeText(getActiveText());
  copyTextBtn.textContent = "Copied!";
  setTimeout(() => (copyTextBtn.textContent = "Copy Text"), 1500);
});

downloadTxtBtn.addEventListener("click", () => {
  if (!lastResult) return;
  downloadBlob(getActiveText(), "transcript.txt", "text/plain;charset=utf-8");
});

downloadSrtBtn.addEventListener("click", () => {
  if (!lastResult) return;
  downloadBlob(lastResult.srt || "", "transcript.srt", "text/plain;charset=utf-8");
});

downloadJsonBtn.addEventListener("click", () => {
  if (!lastResult) return;
  downloadBlob(
    JSON.stringify(lastResult, null, 2),
    "transcript.json",
    "application/json;charset=utf-8"
  );
});
