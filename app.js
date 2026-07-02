import {
  FilesetResolver,
  FaceDetector,
  HandLandmarker,
} from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/vision_bundle.mjs";

const CONFIG = {
  NOSE_PINCH_RADIUS_SCALE: 0.4,
  WAVE_WINDOW_FRAMES: 12,
  WAVE_MIN_REVERSALS: 1,
  WAVE_DEADZONE_SCALE: 0.015,
  WAVE_MIN_EXTENSION_SCALE: 1.2,
  ACTIVATE_HOLD_FRAMES: 3,
  DEACTIVATE_HOLD_FRAMES: 6,
};

const NOSE_TIP_KEYPOINT_INDEX = 2;

const video = document.getElementById("video");
const canvas = document.getElementById("canvas");
const ctx = canvas.getContext("2d");
const reactionGif = document.getElementById("reaction-gif");
const reactionAudio = document.getElementById("reaction-audio");
const startScreen = document.getElementById("start-screen");
const startBtn = document.getElementById("start-btn");
const statusText = document.getElementById("status-text");

let faceDetector = null;
let handLandmarker = null;

let waveXBuffer = [];
let trueStreak = 0;
let falseStreak = 0;
let gestureActive = false;
let wasActive = false;

function setStatus(msg) {
  statusText.textContent = msg;
}

async function createDetectors() {
  const vision = await FilesetResolver.forVisionTasks(
    "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm"
  );

  async function makeFaceDetector(delegate) {
    return FaceDetector.createFromOptions(vision, {
      baseOptions: {
        modelAssetPath: "models/blaze_face_short_range.tflite",
        delegate,
      },
      runningMode: "VIDEO",
      minDetectionConfidence: 0.5,
    });
  }

  async function makeHandLandmarker(delegate) {
    return HandLandmarker.createFromOptions(vision, {
      baseOptions: {
        modelAssetPath: "models/hand_landmarker.task",
        delegate,
      },
      runningMode: "VIDEO",
      numHands: 2,
      minHandDetectionConfidence: 0.5,
      minTrackingConfidence: 0.5,
    });
  }

  try {
    faceDetector = await makeFaceDetector("GPU");
    handLandmarker = await makeHandLandmarker("GPU");
  } catch (e) {
    setStatus("GPU acceleration unavailable, falling back to CPU...");
    faceDetector = await makeFaceDetector("CPU");
    handLandmarker = await makeHandLandmarker("CPU");
  }
}

function dist(ax, ay, bx, by) {
  return Math.hypot(ax - bx, ay - by);
}

function processFrame(w, h, tsMs) {
  const faceResult = faceDetector.detectForVideo(video, tsMs);
  if (!faceResult.detections || faceResult.detections.length === 0) {
    waveXBuffer = [];
    return finalize(false);
  }

  const detection = faceResult.detections[0];
  const bbox = detection.boundingBox;
  const faceWPx = bbox.width;
  const faceCx = bbox.originX + bbox.width / 2;
  const faceCy = bbox.originY + bbox.height / 2;
  const keypoints = detection.keypoints || detection.normalizedKeypoints || [];
  const noseKp = keypoints[NOSE_TIP_KEYPOINT_INDEX];
  if (!noseKp) {
    waveXBuffer = [];
    return finalize(false);
  }
  const nosePoint = [noseKp.x * w, noseKp.y * h];

  const handResult = handLandmarker.detectForVideo(video, tsMs);
  const handLandmarks = handResult.landmarks || [];
  if (handLandmarks.length < 2) {
    waveXBuffer = [];
    return finalize(false);
  }

  const pinchPoints = handLandmarks.map((lm) => {
    const thumbTip = lm[4];
    const indexTip = lm[8];
    return [
      ((thumbTip.x + indexTip.x) / 2) * w,
      ((thumbTip.y + indexTip.y) / 2) * h,
    ];
  });

  const distsToNose = pinchPoints.map((p) =>
    dist(p[0], p[1], nosePoint[0], nosePoint[1])
  );
  const noseHandIdx = distsToNose[0] < distsToNose[1] ? 0 : 1;
  const waveHandIdx = 1 - noseHandIdx;

  const noseHandActive =
    distsToNose[noseHandIdx] <= CONFIG.NOSE_PINCH_RADIUS_SCALE * faceWPx;

  const waveWrist = handLandmarks[waveHandIdx][0];
  const waveX = waveWrist.x * w;
  const waveY = waveWrist.y * h;
  waveXBuffer.push(waveX);
  if (waveXBuffer.length > CONFIG.WAVE_WINDOW_FRAMES) {
    waveXBuffer.shift();
  }

  const distFromFace = dist(waveX, waveY, faceCx, faceCy);
  const extended = distFromFace >= CONFIG.WAVE_MIN_EXTENSION_SCALE * faceWPx;

  let reversals = 0;
  if (waveXBuffer.length >= 3) {
    const deadzone = CONFIG.WAVE_DEADZONE_SCALE * faceWPx;
    const rawDeltas = [];
    for (let i = 0; i < waveXBuffer.length - 1; i++) {
      rawDeltas.push(waveXBuffer[i + 1] - waveXBuffer[i]);
    }
    const deltas = rawDeltas.filter((d) => Math.abs(d) >= deadzone);
    for (let i = 1; i < deltas.length; i++) {
      if (deltas[i] > 0 !== deltas[i - 1] > 0) {
        reversals++;
      }
    }
  }

  const waveHandActive = extended && reversals >= CONFIG.WAVE_MIN_REVERSALS;
  const rawActive = noseHandActive && waveHandActive;

  return finalize(rawActive);
}

function finalize(rawActive) {
  if (rawActive) {
    trueStreak++;
    falseStreak = 0;
  } else {
    falseStreak++;
    trueStreak = 0;
  }

  if (!gestureActive && trueStreak >= CONFIG.ACTIVATE_HOLD_FRAMES) {
    gestureActive = true;
  } else if (gestureActive && falseStreak >= CONFIG.DEACTIVATE_HOLD_FRAMES) {
    gestureActive = false;
  }

  return gestureActive;
}

function updateOverlay(active) {
  if (active && !wasActive) {
    reactionGif.src = "assets/reaction.gif?" + Date.now();
    reactionGif.classList.add("active");
    reactionAudio.currentTime = 0;
    reactionAudio.play().catch(() => {});
  } else if (!active && wasActive) {
    reactionGif.classList.remove("active");
    reactionAudio.pause();
    reactionAudio.currentTime = 0;
  }
  wasActive = active;
}

function drawMirroredFrame(w, h) {
  ctx.save();
  ctx.scale(-1, 1);
  ctx.drawImage(video, -w, 0, w, h);
  ctx.restore();
}

function loop() {
  if (video.readyState >= 2) {
    const w = video.videoWidth;
    const h = video.videoHeight;
    if (w && h) {
      if (canvas.width !== w || canvas.height !== h) {
        canvas.width = w;
        canvas.height = h;
      }
      drawMirroredFrame(w, h);
      const active = processFrame(w, h, performance.now());
      updateOverlay(active);
    }
  }
  requestAnimationFrame(loop);
}

async function start() {
  startBtn.disabled = true;
  setStatus("Requesting camera access...");
  try {
    const stream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: "user", width: { ideal: 1280 }, height: { ideal: 720 } },
      audio: false,
    });
    video.srcObject = stream;
    await video.play();
  } catch (e) {
    setStatus("Camera access failed: " + e.message);
    startBtn.disabled = false;
    return;
  }

  setStatus("Loading gesture models...");
  try {
    await createDetectors();
  } catch (e) {
    setStatus("Failed to load models: " + e.message);
    startBtn.disabled = false;
    return;
  }

  startScreen.classList.add("hidden");
  requestAnimationFrame(loop);
}

startBtn.addEventListener("click", start);
