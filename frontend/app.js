/**
 * HairSense Frontend Application Logic
 * Implements FE-001 through FE-009 per Frontend Specification V1.
 */

(function () {
  'use strict';

  // Application State
  const state = {
    selectedFile: null,
    analysisResult: null, // { face_shape, confidence, probabilities, metrics }
    preferences: {
      hair_texture: 'straight',
      maintenance_preference: 'low',
    },
    recommendations: [],
    selectedStyle: null,
    photo: null, // the photo or scan frame that passed the check
    previewAllowed: false, // the visitor agreed to send it to Google
    previewDeclined: false, // said "Not now", so tapping cuts stops asking
    photoUrl: null,
    look: null, // preview URL on the stage, null for the original photo
    previews: {}, // style id -> object URL, so a cut is only paid for once
  };

  // DOM Elements
  const screens = {
    landing: document.getElementById('screen-landing'),
    upload: document.getElementById('screen-upload'),
    qualityFailed: document.getElementById('screen-quality-failed'),
    reveal: document.getElementById('screen-reveal'),
    questions: document.getElementById('screen-questions'),
    results: document.getElementById('screen-results'),
    detail: document.getElementById('screen-detail'),
    barberSheet: document.getElementById('screen-barber-sheet'),
  };

  const elements = {
    // Header & Global
    errorBanner: document.getElementById('error-banner'),
    errorBannerText: document.getElementById('error-banner-text'),
    errorBannerClose: document.getElementById('error-banner-close'),
    loadingOverlay: document.getElementById('loading-overlay'),
    loadingTitle: document.getElementById('loading-title'),
    loadingMsg: document.getElementById('loading-msg'),
    srStatus: document.getElementById('sr-status'),

    // Privacy dialog
    privacyDialog: document.getElementById('privacy-dialog'),
    btnPrivacy: document.getElementById('btn-privacy'),
    btnPrivacyNote: document.getElementById('btn-privacy-note'),
    btnPrivacyClose: document.getElementById('btn-privacy-close'),

    // Screen 1: Landing
    ctaStart: document.getElementById('cta-start'),

    // Screen 2: Upload
    btnBackLanding: document.getElementById('btn-back-landing'),
    dropzone: document.getElementById('dropzone'),
    fileInput: document.getElementById('file-input'),
    dropzonePrompt: document.getElementById('dropzone-prompt'),
    previewWrapper: document.getElementById('preview-wrapper'),
    imagePreview: document.getElementById('image-preview'),
    btnChangePhoto: document.getElementById('btn-change-photo'),
    btnUpload: document.getElementById('btn-upload'),

    // Screen 3: Quality Failed
    qualityErrorMsg: document.getElementById('quality-error-message'),
    btnRetryUpload: document.getElementById('btn-retry-upload'),

    // Screen 4: Questions
    preferencesForm: document.getElementById('preferences-form'),
    btnSubmitPreferences: document.getElementById('btn-submit-preferences'),

    // Screen 5: Results
    detectedShapeName: document.getElementById('detected-shape-name'),
    detectedShapeConfidence: document.getElementById('detected-shape-confidence'),
    recommendationsContainer: document.getElementById('recommendations-container'),
    btnRefineInputs: document.getElementById('btn-refine-inputs'),

    // Screen 6: Detail
    btnBackToResults: document.getElementById('btn-back-to-results'),
    detailRankBadge: document.getElementById('detail-rank-badge'),
    detailStyleName: document.getElementById('detail-style-name'),
    detailStyleDesc: document.getElementById('detail-style-desc'),
    detailScorePct: document.getElementById('detail-score-pct'),
    detailExplanationHeadline: document.getElementById('detail-explanation-headline'),
    detailExplanationBody: document.getElementById('detail-explanation-body'),
    detailStylingTip: document.getElementById('detail-styling-tip'),
    barFillFace: document.getElementById('bar-fill-face'),
    barValFace: document.getElementById('bar-val-face'),
    barFillTexture: document.getElementById('bar-fill-texture'),
    barValTexture: document.getElementById('bar-val-texture'),
    barFillMaint: document.getElementById('bar-fill-maint'),
    barValMaint: document.getElementById('bar-val-maint'),
    barFillSpecificity: document.getElementById('bar-fill-specificity'),
    barValSpecificity: document.getElementById('bar-val-specificity'),
    barFillMaintFit: document.getElementById('bar-fill-maint-fit'),
    barValMaintFit: document.getElementById('bar-val-maint-fit'),
    btnGetBarberSheet: document.getElementById('btn-get-barber-sheet'),

    // Screen 7: Barber Sheet
    btnBackToDetail: document.getElementById('btn-back-to-detail'),
    barberSheetTitle: document.getElementById('barber-sheet-title'),
    barberSides: document.getElementById('barber-sides'),
    barberTop: document.getElementById('barber-top'),
    barberTechnique: document.getElementById('barber-technique'),
    barberFinish: document.getElementById('barber-finish'),
    barberInterval: document.getElementById('barber-interval'),
    btnCopyBarber: document.getElementById('btn-copy-barber'),
    btnCompareOthers: document.getElementById('btn-compare-others'),
  };

  const prefersReducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)');

  // --- Screen Navigation Helper ---
  function announce(message) {
    if (!elements.srStatus || !message) return;
    elements.srStatus.textContent = '';
    window.setTimeout(() => {
      elements.srStatus.textContent = message;
    }, 30);
  }

  function showScreen(screenKey) {
    Object.keys(screens).forEach((key) => {
      if (key === screenKey) {
        screens[key].classList.remove('hidden');
        screens[key].classList.add('active');
      } else {
        screens[key].classList.add('hidden');
        screens[key].classList.remove('active');
      }
    });

    // The camera never stays on once the upload screen is left.
    if (screenKey !== 'upload') stopCamera();

    window.scrollTo({
      top: 0,
      behavior: prefersReducedMotion.matches ? 'auto' : 'smooth',
    });

    // Move keyboard focus to the new screen's heading so screen readers and
    // keyboard users land in the right place.
    const activeScreen = screens[screenKey];
    const heading = activeScreen && activeScreen.querySelector('h1, h2');
    if (heading) {
      if (!heading.hasAttribute('tabindex')) {
        heading.setAttribute('tabindex', '-1');
      }
      heading.focus({ preventScroll: true });
      announce(heading.textContent.trim());
    }
  }

  function escapeHtml(text) {
    const named = { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&apos;' };
    return String(text ?? '').replace(/[&<>"']/g, (c) => named[c]);
  }

  // Clipper guard sizes (#2, #0.5) become small mono tags on the barber sheet.
  function withGuardTags(text) {
    return escapeHtml(text).replace(/#\d+(?:\.\d+)?/g, (g) => `<span class="guard">${g}</span>`);
  }

  // --- Loading & Error Helpers ---
  function showLoading(title, message) {
    elements.loadingTitle.textContent = title || 'Working';
    elements.loadingMsg.textContent = message || 'Please wait a moment.';
    elements.loadingOverlay.classList.remove('hidden');
  }

  function hideLoading() {
    elements.loadingOverlay.classList.add('hidden');
  }

  function showError(msg) {
    elements.errorBannerText.textContent = msg;
    elements.errorBanner.classList.remove('hidden');
  }

  function hideError() {
    elements.errorBanner.classList.add('hidden');
  }

  elements.errorBannerClose.addEventListener('click', hideError);

  // --- Privacy Policy Dialog ---
  let privacyTrigger = null;

  function openPrivacyDialog(trigger) {
    if (!elements.privacyDialog) return;
    privacyTrigger = trigger || null;
    if (typeof elements.privacyDialog.showModal === 'function') {
      elements.privacyDialog.showModal();
    } else {
      elements.privacyDialog.setAttribute('open', '');
    }
    elements.btnPrivacyClose.focus();
  }

  function closePrivacyDialog() {
    if (!elements.privacyDialog) return;
    if (typeof elements.privacyDialog.close === 'function') {
      elements.privacyDialog.close();
    } else {
      elements.privacyDialog.removeAttribute('open');
    }
    if (privacyTrigger) {
      privacyTrigger.focus();
      privacyTrigger = null;
    }
  }

  if (elements.btnPrivacy) {
    elements.btnPrivacy.addEventListener('click', () => openPrivacyDialog(elements.btnPrivacy));
  }
  if (elements.btnPrivacyNote) {
    elements.btnPrivacyNote.addEventListener('click', () =>
      openPrivacyDialog(elements.btnPrivacyNote)
    );
  }
  if (elements.btnPrivacyClose) {
    elements.btnPrivacyClose.addEventListener('click', closePrivacyDialog);
  }
  if (elements.privacyDialog) {
    elements.privacyDialog.addEventListener('click', (e) => {
      if (e.target === elements.privacyDialog) closePrivacyDialog();
    });
    // Fires for Escape and other native closes, restoring focus to the opener.
    elements.privacyDialog.addEventListener('close', () => {
      if (privacyTrigger) {
        privacyTrigger.focus();
        privacyTrigger = null;
      }
    });
  }

  // --- FE-001: Landing Screen ---
  elements.ctaStart.addEventListener('click', () => {
    showScreen('upload');
  });

  elements.btnBackLanding.addEventListener('click', () => {
    showScreen('landing');
  });

  // --- FE-002: Upload Screen (Client-side Pre-checks) ---
  const MAX_UPLOAD_DIMENSION = 1600;
  const MAX_UPLOAD_BYTES = 1.5 * 1024 * 1024;
  let selectionToken = 0;

  // Downscale large photos in the browser before upload. This cuts upload time
  // and memory use while keeping enough resolution for landmark detection.
  async function prepareUploadFile(file) {
    if (typeof createImageBitmap !== 'function') return file;

    let bitmap;
    try {
      bitmap = await createImageBitmap(file);
    } catch (err) {
      console.warn('Client-side resize skipped', err);
      return file;
    }

    try {
      const longestSide = Math.max(bitmap.width, bitmap.height);
      const scale = Math.min(1, MAX_UPLOAD_DIMENSION / longestSide);
      if (scale === 1 && file.size <= MAX_UPLOAD_BYTES) return file;

      const canvas = document.createElement('canvas');
      canvas.width = Math.max(1, Math.round(bitmap.width * scale));
      canvas.height = Math.max(1, Math.round(bitmap.height * scale));
      const context = canvas.getContext('2d');
      if (!context) return file;

      context.drawImage(bitmap, 0, 0, canvas.width, canvas.height);
      const blob = await new Promise((resolve) => {
        canvas.toBlob(resolve, 'image/jpeg', 0.9);
      });
      if (!blob || blob.size >= file.size) return file;

      const baseName = file.name.replace(/\.(png|jpe?g)$/i, '') || 'photo';
      return new File([blob], `${baseName}.jpg`, { type: 'image/jpeg' });
    } catch (err) {
      console.warn('Client-side resize skipped', err);
      return file;
    } finally {
      if (typeof bitmap.close === 'function') bitmap.close();
    }
  }

  async function handleSelectedFile(file) {
    hideError();
    if (!file) return;

    // Validate type (JPEG / PNG)
    const validTypes = ['image/jpeg', 'image/png', 'image/jpg'];
    if (!validTypes.includes(file.type)) {
      showError('Unsupported format. Please select a JPEG or PNG image.');
      return;
    }

    // Validate size (10 MB max)
    const maxSize = 10 * 1024 * 1024;
    if (file.size > maxSize) {
      showError('File is too large. Maximum file size is 10 MB.');
      return;
    }

    const token = ++selectionToken;
    const uploadFile = await prepareUploadFile(file);
    if (token !== selectionToken) return;

    state.selectedFile = uploadFile;

    // Preview
    const reader = new FileReader();
    reader.onload = (e) => {
      if (token !== selectionToken) return;
      elements.imagePreview.src = e.target.result;
      elements.dropzonePrompt.classList.add('hidden');
      elements.previewWrapper.classList.remove('hidden');
      elements.btnUpload.disabled = false;
    };
    reader.readAsDataURL(uploadFile);
  }

  elements.fileInput.addEventListener('change', (e) => {
    if (e.target.files && e.target.files[0]) {
      handleSelectedFile(e.target.files[0]);
    }
  });

  // Drag and drop events
  elements.dropzone.addEventListener('dragover', (e) => {
    e.preventDefault();
    elements.dropzone.classList.add('dragover');
  });

  elements.dropzone.addEventListener('dragleave', () => {
    elements.dropzone.classList.remove('dragover');
  });

  elements.dropzone.addEventListener('drop', (e) => {
    e.preventDefault();
    elements.dropzone.classList.remove('dragover');
    if (e.dataTransfer.files && e.dataTransfer.files[0]) {
      handleSelectedFile(e.dataTransfer.files[0]);
    }
  });

  elements.btnChangePhoto.addEventListener('click', (e) => {
    e.stopPropagation();
    elements.fileInput.value = '';
    state.selectedFile = null;
    elements.btnUpload.disabled = true;
    elements.previewWrapper.classList.add('hidden');
    elements.dropzonePrompt.classList.remove('hidden');
    elements.fileInput.click();
  });

  // Photo analysis trigger
  elements.btnUpload.addEventListener('click', async () => {
    if (!state.selectedFile) return;

    showLoading(
      'Measuring your face',
      'Finding 478 landmarks and checking the photo'
    );

    const formData = new FormData();
    formData.append('file', state.selectedFile);

    try {
      const response = await fetch('/api/analyze-photo', {
        method: 'POST',
        body: formData,
      });

      const data = await response.json();
      hideLoading();

      if (!response.ok) {
        showError(data.detail || 'Failed to process photo.');
        return;
      }

      if (!data.passed) {
        // Quality check failure -> FE-003
        elements.qualityErrorMsg.textContent =
          data.primary_error || 'Photo did not meet image quality standards.';
        showScreen('qualityFailed');
        return;
      }

      // Quality passed -> Save analysis and show the measured face
      state.analysisResult = data;
      usePhoto(state.selectedFile);
      openReveal();
    } catch (err) {
      hideLoading();
      showError('Unable to connect to the backend server. Please check your connection.');
    }
  });

  // --- Haircut preview: the photo goes to Google only after the visitor agrees ---
  const preview = {
    box: document.getElementById('preview-box'),
    start: document.getElementById('btn-preview'),
    consent: document.getElementById('preview-consent'),
    agree: document.getElementById('btn-preview-agree'),
    cancel: document.getElementById('btn-preview-cancel'),
    status: document.getElementById('preview-status'),
    note: document.getElementById('preview-note'),
    pending: new Set(), // style ids being made, so a second click cannot pay twice
  };

  fetch('/health')
    .then((res) => res.json())
    .then((data) => {
      preview.available = Boolean(data.preview_available);
      preview.box.classList.toggle('hidden', !preview.available);
      document.getElementById('preview-off').classList.toggle('hidden', preview.available);
    })
    .catch(() => {});

  function usePhoto(photo) {
    Object.values(state.previews).forEach((url) => URL.revokeObjectURL(url));
    state.previews = {};
    state.photo = photo;
    if (state.photoUrl) URL.revokeObjectURL(state.photoUrl);
    state.photoUrl = URL.createObjectURL(photo);
    state.look = null;
  }

  function resetPreview() {
    const style = state.selectedStyle;
    const url = state.previews[style.style_id];
    const busy = preview.pending.has(style.style_id);
    preview.consent.classList.add('hidden');
    preview.status.textContent = busy ? 'Making the preview. This can take up to a minute.' : '';
    preview.note.classList.toggle('hidden', !url);
    preview.start.classList.toggle('hidden', Boolean(url) || busy);
    studio.wipe.classList.toggle('is-busy', busy);
    showLook(url || null, style.style_name);
  }

  // --- Face reveal: draw what was measured on the visitor's own photo ---
  const reveal = {
    stage: document.getElementById('reveal-stage'),
    photo: document.getElementById('reveal-photo'),
    map: document.getElementById('reveal-map'),
    next: document.getElementById('btn-reveal-next'),
    retake: document.getElementById('btn-reveal-retake'),
  };

  function capitalize(text) {
    return text.charAt(0).toUpperCase() + text.slice(1);
  }

  // Closed smooth curve through the midpoints of the outline points.
  function outlinePath(points) {
    const mid = (a, b) => `${(a[0] + b[0]) / 2} ${(a[1] + b[1]) / 2}`;
    const last = points[points.length - 1];
    const curves = points.map(
      (point, i) => `Q ${point[0]} ${point[1]} ${mid(point, points[(i + 1) % points.length])}`
    );
    return `M ${mid(last, points[0])} ${curves.join(' ')} Z`;
  }

  function drawFaceMap(faceMap) {
    reveal.map.replaceChildren();
    if (!faceMap) return;
    const width = reveal.photo.naturalWidth;
    const height = reveal.photo.naturalHeight;
    const scale = ([x, y]) => [x * width, y * height];
    reveal.map.setAttribute('viewBox', `0 0 ${width} ${height}`);

    const add = (d, className, delay) => {
      const path = document.createElementNS('http://www.w3.org/2000/svg', 'path');
      path.setAttribute('d', d);
      path.setAttribute('pathLength', '1');
      path.setAttribute('class', className);
      path.style.animationDelay = `${delay}ms`;
      reveal.map.appendChild(path);
    };
    ['length', 'forehead', 'cheekbones', 'jaw'].forEach((name, i) => {
      const [from, to] = faceMap.lines[name].map(scale);
      add(`M ${from[0]} ${from[1]} L ${to[0]} ${to[1]}`, 'map-line', 200 + i * 200);
    });
    add(outlinePath(faceMap.outline.map(scale)), 'map-outline', 1100);
  }

  function openReveal() {
    const result = state.analysisResult;
    const shape = capitalize(result.face_shape);
    elements.detectedShapeName.textContent = shape;
    document.getElementById('studio-shape').textContent = shape;
    elements.detectedShapeConfidence.textContent = `${Math.round(result.confidence * 100)}% classifier confidence`;

    const measures = result.measurements || {};
    [
      ['measure-length', measures.aspect_ratio],
      ['measure-forehead', measures.forehead_to_cheek_ratio],
      ['measure-jaw', measures.jaw_to_cheek_ratio],
    ].forEach(([id, ratio]) => {
      document.getElementById(id).textContent = ratio ? `${ratio.toFixed(2)}×` : 'n/a';
    });

    reveal.photo.onload = () => {
      const ratio = reveal.photo.naturalWidth / reveal.photo.naturalHeight;
      reveal.stage.style.setProperty('--ratio', ratio);
      studio.stage.style.setProperty('--ratio', ratio);
      drawFaceMap(result.face_map);
    };
    reveal.map.replaceChildren();
    reveal.photo.src = state.photoUrl;
    showScreen('reveal');
  }

  reveal.next.addEventListener('click', () => showScreen('questions'));
  reveal.retake.addEventListener('click', () => {
    elements.btnRetryUpload.click();
  });

  // --- Studio stage: the photo, with the chosen cut wiped over it ---
  const studio = {
    stage: document.getElementById('studio-stage'),
    photo: document.getElementById('studio-photo'),
    look: document.getElementById('studio-look'),
    wipe: document.getElementById('studio-wipe'),
    original: document.getElementById('btn-original'),
    rank: document.getElementById('studio-rank'),
    name: document.getElementById('studio-name'),
    fit: document.getElementById('studio-fit'),
    desc: document.getElementById('studio-desc'),
    filters: document.getElementById('strip-filters'),
  };

  function setOriginalShown(shown) {
    studio.look.classList.toggle('hidden', shown || !state.look);
    studio.original.setAttribute('aria-pressed', String(shown));
    studio.original.textContent = shown ? 'Show the cut' : 'Show original';
  }

  function showLook(url, name) {
    const changed = url !== state.look;
    state.look = url;
    studio.photo.src = state.photoUrl;
    studio.original.classList.toggle('hidden', !url);
    if (url) {
      studio.look.alt = `AI preview of the ${name} on your photo`;
      if (changed) {
        studio.look.src = url;
        [studio.look, studio.wipe].forEach((node) => {
          node.classList.remove('is-wiping');
          void node.offsetWidth; // restart the animation
          node.classList.add('is-wiping');
        });
      }
    }
    setOriginalShown(false);
  }

  studio.original.addEventListener('click', () => {
    setOriginalShown(studio.original.getAttribute('aria-pressed') !== 'true');
  });
  studio.wipe.addEventListener('animationend', () => studio.wipe.classList.remove('is-wiping'));

  async function requestPreview() {
    const photo = state.photo;
    const id = state.selectedStyle && state.selectedStyle.style_id;
    if (!photo || !id || preview.pending.has(id)) return;

    preview.pending.add(id);
    resetPreview();

    const formData = new FormData();
    formData.append('file', photo, 'photo.jpg');
    formData.append('style_id', id);
    formData.append('consent', 'true');

    let problem = '';
    try {
      const response = await fetch('/api/preview', { method: 'POST', body: formData });
      if (response.ok) {
        const blob = await response.blob();
        if (photo === state.photo) {
          state.previews[id] = URL.createObjectURL(blob);
          addTileLook(id);
        }
      } else {
        const data = await response.json().catch(() => ({}));
        problem = data.detail || 'The preview could not be made.';
      }
    } catch (err) {
      problem = 'Unable to reach the server. Please try again.';
    }
    preview.pending.delete(id);

    // The visitor may have opened another cut while waiting.
    if (state.selectedStyle && state.selectedStyle.style_id === id) {
      resetPreview();
      preview.status.textContent = problem;
    }
  }

  function startPreview() {
    if (state.previewAllowed) {
      requestPreview();
      return;
    }
    preview.start.classList.add('hidden');
    preview.consent.classList.remove('hidden');
    preview.agree.focus();
  }

  preview.start.addEventListener('click', startPreview);

  // Tapping a cut tries it on. One at a time, because every preview is paid for;
  // while one is being made, other cuts keep their button.
  function tryTappedCut() {
    const id = state.selectedStyle.style_id;
    if (!preview.available || state.previews[id] || preview.pending.size) return;
    if (state.previewDeclined && !state.previewAllowed) return;
    startPreview();
  }

  preview.agree.addEventListener('click', () => {
    state.previewAllowed = true;
    requestPreview();
  });

  preview.cancel.addEventListener('click', () => {
    state.previewDeclined = true;
    resetPreview();
    preview.start.focus();
  });

  // --- Camera scan: send still frames to the same quality check until one passes ---
  const SCAN_INTERVAL_MS = 2500; // 24 a minute at most, under the API limit of 30
  const SCAN_MAX_FRAMES = 10;
  const camera = {
    panel: document.getElementById('camera-panel'),
    video: document.getElementById('camera-video'),
    status: document.getElementById('camera-status'),
    start: document.getElementById('btn-camera-start'),
    stop: document.getElementById('btn-camera-stop'),
    retry: document.getElementById('btn-camera-retry'),
    uploadActions: document.getElementById('upload-actions'),
    stream: null,
    session: 0, // bumped on every stop so late responses are ignored
  };

  function setCameraStatus(text) {
    if (camera.status.textContent !== text) camera.status.textContent = text;
  }

  function stopCamera() {
    camera.session += 1;
    if (camera.stream) camera.stream.getTracks().forEach((track) => track.stop());
    camera.stream = null;
    camera.video.srcObject = null;
    camera.panel.classList.add('hidden');
    elements.dropzone.classList.remove('hidden');
    camera.uploadActions.classList.remove('hidden');
  }

  async function startCamera() {
    hideError();
    stopCamera();
    const session = camera.session;
    elements.dropzone.classList.add('hidden');
    camera.uploadActions.classList.add('hidden');
    camera.retry.classList.add('hidden');
    camera.panel.classList.remove('hidden');
    setCameraStatus('Allow camera access to start');

    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: 'user', width: { ideal: 1280 }, height: { ideal: 960 } },
        audio: false,
      });
      if (session !== camera.session) {
        stream.getTracks().forEach((track) => track.stop());
        return;
      }
      camera.stream = stream;
      camera.video.srcObject = stream;
      await camera.video.play();
    } catch (err) {
      if (session !== camera.session) return;
      stopCamera();
      showError(
        err && err.name === 'NotAllowedError'
          ? 'Camera access was blocked. Allow it in your browser, or upload a photo instead.'
          : 'No camera could be started. You can upload a photo instead.'
      );
      return;
    }
    scanFrames(session);
  }

  function grabFrame() {
    const { videoWidth, videoHeight } = camera.video;
    if (!videoWidth || !videoHeight) return Promise.resolve(null);
    const scale = Math.min(1, 1280 / Math.max(videoWidth, videoHeight));
    const canvas = document.createElement('canvas');
    canvas.width = Math.round(videoWidth * scale);
    canvas.height = Math.round(videoHeight * scale);
    canvas.getContext('2d').drawImage(camera.video, 0, 0, canvas.width, canvas.height);
    return new Promise((resolve) => canvas.toBlob(resolve, 'image/jpeg', 0.9));
  }

  async function scanFrames(session) {
    const wait = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
    setCameraStatus('Hold still and look straight at the camera');

    for (let frame = 0; frame < SCAN_MAX_FRAMES; frame += 1) {
      await wait(SCAN_INTERVAL_MS);
      if (session !== camera.session) return;
      const blob = await grabFrame();
      if (!blob) continue;

      const formData = new FormData();
      formData.append('file', blob, 'scan.jpg');
      try {
        const response = await fetch('/api/analyze-photo', { method: 'POST', body: formData });
        const data = await response.json();
        if (session !== camera.session) return;
        if (!response.ok) {
          stopCamera();
          showError(data.detail || 'The scan could not be checked.');
          return;
        }
        if (data.passed) {
          state.analysisResult = data;
          usePhoto(blob);
          openReveal();
          return;
        }
        setCameraStatus(data.primary_error || 'Adjust your position and hold still');
      } catch (err) {
        if (session !== camera.session) return;
        stopCamera();
        showError('Unable to connect to the backend server. Please check your connection.');
        return;
      }
    }

    // Give up and release the camera rather than keep sending frames.
    camera.stream.getTracks().forEach((track) => track.stop());
    camera.stream = null;
    setCameraStatus(`Scan paused. ${camera.status.textContent}`);
    camera.retry.classList.remove('hidden');
  }

  if (navigator.mediaDevices && navigator.mediaDevices.getUserMedia) {
    camera.start.classList.remove('hidden');
  }
  camera.start.addEventListener('click', startCamera);
  camera.retry.addEventListener('click', startCamera);
  camera.stop.addEventListener('click', stopCamera);
  window.addEventListener('pagehide', stopCamera);
  document.addEventListener('visibilitychange', () => {
    if (document.hidden && !camera.panel.classList.contains('hidden')) stopCamera();
  });

  // --- FE-003: Quality Failure Screen ---
  elements.btnRetryUpload.addEventListener('click', () => {
    elements.fileInput.value = '';
    state.selectedFile = null;
    elements.btnUpload.disabled = true;
    elements.previewWrapper.classList.add('hidden');
    elements.dropzonePrompt.classList.remove('hidden');
    showScreen('upload');
  });

  // --- FE-004: Questions Screen ---
  elements.preferencesForm.addEventListener('submit', async (e) => {
    e.preventDefault();

    const textureEl = document.querySelector('input[name="hair_texture"]:checked');
    const maintEl = document.querySelector('input[name="maintenance_preference"]:checked');

    state.preferences.hair_texture = textureEl ? textureEl.value : 'straight';
    state.preferences.maintenance_preference = maintEl ? maintEl.value : 'low';

    showLoading(
      'Ranking the 30 cuts',
      'Scoring each cut for your face, hair and upkeep'
    );

    try {
      const payload = {
        face_shape: state.analysisResult.face_shape,
        confidence: state.analysisResult.confidence,
        probabilities: state.analysisResult.probabilities,
        hair_texture: state.preferences.hair_texture,
        maintenance_preference: state.preferences.maintenance_preference,
        top_n: 30,
      };

      const res = await fetch('/api/recommend', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      });

      const recs = await res.json();
      hideLoading();

      if (!res.ok) {
        showError(recs.detail || 'Failed to calculate recommendations.');
        return;
      }

      state.recommendations = recs;
      renderResultsDashboard();
      showScreen('results');
    } catch (err) {
      hideLoading();
      showError('Network error while requesting recommendations.');
    }
  });

  // --- FE-005: Results Dashboard ---
  function addTileLook(id) {
    const tile = elements.recommendationsContainer.querySelector(`[data-style="${id}"]`);
    if (!tile || !state.previews[id] || tile.querySelector('img')) return;
    const image = document.createElement('img');
    image.src = state.previews[id];
    image.alt = '';
    tile.classList.add('has-look');
    tile.insertBefore(image, tile.querySelector('.cut-name'));
  }

  function selectCut(item) {
    state.selectedStyle = item;
    state.barberSheet = null;
    studio.rank.textContent = item.rank === 1 ? 'Best fit for your face and hair' : `Rank ${item.rank}`;
    studio.name.textContent = item.style_name;
    studio.fit.textContent = `${item.compatibility_percentage}%`;
    studio.desc.textContent = item.description;
    elements.recommendationsContainer.querySelectorAll('.cut-tile').forEach((tile) => {
      tile.setAttribute('aria-pressed', String(tile.dataset.style === item.style_id));
    });
    resetPreview();
  }

  function filterCuts(length) {
    studio.filters.querySelectorAll('button').forEach((button) => {
      button.setAttribute('aria-pressed', String(button.dataset.length === length));
    });
    elements.recommendationsContainer.querySelectorAll('.cut-tile').forEach((tile) => {
      tile.classList.toggle('hidden', Boolean(length) && tile.dataset.length !== length);
    });
    elements.recommendationsContainer.scrollLeft = 0;
  }

  function renderResultsDashboard() {
    elements.recommendationsContainer.replaceChildren();
    state.recommendations.forEach((item) => {
      const tile = document.createElement('button');
      tile.type = 'button';
      tile.className = 'cut-tile';
      tile.dataset.style = item.style_id;
      tile.dataset.length = item.hair_length;
      tile.innerHTML = `
        <span class="cut-meta"><span>${Number(item.rank)}</span><span>${Number(item.compatibility_percentage)}%<span class="sr-only"> fit</span></span></span>
        <span class="cut-name">${escapeHtml(item.style_name)}</span>
      `;
      tile.addEventListener('click', () => {
        selectCut(item);
        announce(`${item.style_name}, ${item.compatibility_percentage}% fit`);
        tryTappedCut();
      });
      elements.recommendationsContainer.appendChild(tile);
      addTileLook(item.style_id);
    });
    filterCuts('');
    selectCut(state.recommendations[0]);
  }

  studio.filters.addEventListener('click', (e) => {
    const button = e.target.closest('button');
    if (button) filterCuts(button.dataset.length);
  });

  document.getElementById('btn-studio-why').addEventListener('click', () => {
    openStyleDetail(state.selectedStyle);
  });
  document.getElementById('btn-studio-sheet').addEventListener('click', () => {
    openBarberSheet('results');
  });

  elements.btnRefineInputs.addEventListener('click', () => {
    showScreen('questions');
  });

  // --- FE-006: Style Detail Screen ---
  async function openStyleDetail(item) {
    state.selectedStyle = item;
    state.barberSheet = null;

    elements.detailRankBadge.textContent = `Rank ${item.rank}`;
    elements.detailStyleName.textContent = item.style_name;
    elements.detailStyleDesc.textContent = item.description;
    elements.detailScorePct.textContent = `${item.compatibility_percentage}%`;

    // Factor Breakdown Bars
    const bd = item.score_breakdown || {
      face_shape: 0.9,
      texture: 1.0,
      maintenance: 1.0,
      specificity: 0.5,
      maintenance_fit: 0.5,
    };
    const factors = [
      [bd.face_shape ?? 0.9, elements.barValFace, elements.barFillFace],
      [bd.texture ?? 1.0, elements.barValTexture, elements.barFillTexture],
      [bd.maintenance ?? 1.0, elements.barValMaint, elements.barFillMaint],
      [bd.specificity ?? 0.5, elements.barValSpecificity, elements.barFillSpecificity],
      [bd.maintenance_fit ?? 0.5, elements.barValMaintFit, elements.barFillMaintFit],
    ];

    factors.forEach(([score, valueEl, fillEl]) => {
      const pct = Math.round(score * 100);
      valueEl.textContent = `${pct}%`;
      fillEl.style.width = `${pct}%`;
    });

    // Request Explanation
    elements.detailExplanationBody.textContent = 'Writing the explanation…';
    showScreen('detail');

    try {
      const expPayload = {
        style_id: item.style_id,
        face_shape: state.analysisResult.face_shape,
        hair_texture: state.preferences.hair_texture,
        maintenance_preference: state.preferences.maintenance_preference,
        compatibility_percentage: item.compatibility_percentage,
      };

      const res = await fetch('/api/explain', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(expPayload),
      });

      if (res.ok) {
        const expData = await res.json();
        elements.detailExplanationHeadline.textContent = expData.headline;
        elements.detailExplanationBody.textContent = expData.why_it_works;
        elements.detailStylingTip.textContent = expData.styling_tip;
      } else {
        const errorData = await res.json().catch(() => ({}));
        showError(
          errorData.detail ||
            'Could not generate an explanation for this style. You can still view the barber sheet.'
        );
        elements.detailExplanationHeadline.textContent = 'Explanation unavailable';
        elements.detailExplanationBody.textContent =
          'The recommendation is still valid, but the explanation service did not respond. Please try again.';
        elements.detailStylingTip.textContent = 'Try again in a moment.';
      }
    } catch (err) {
      showError('Network error while loading the style explanation.');
      elements.detailExplanationHeadline.textContent = 'Explanation unavailable';
      elements.detailExplanationBody.textContent =
        'The recommendation is still valid, but the explanation could not be loaded. Please try again.';
      elements.detailStylingTip.textContent = 'Try again in a moment.';
    }
  }

  elements.btnBackToResults.addEventListener('click', () => {
    showScreen('results');
  });

  // The sheet opens from the studio or the detail page, and Back returns there.
  let sheetOpener = 'detail';
  function openBarberSheet(from) {
    sheetOpener = from;
    loadBarberSheet(state.selectedStyle);
    showScreen('barberSheet');
  }

  elements.btnGetBarberSheet.addEventListener('click', () => openBarberSheet('detail'));

  // --- FE-007: Barber Sheet Screen ---
  async function loadBarberSheet(item) {
    if (!item) return;

    // Render the recommendation payload immediately so the screen is never empty.
    renderBarberSheet(fallbackBarberCard(item));

    try {
      const res = await fetch(
        `/api/barber-sheet/${encodeURIComponent(item.style_id)}`
      );
      if (!res.ok) throw new Error('Barber sheet request failed');
      const card = await res.json();
      state.barberSheet = card;
      renderBarberSheet(card);
    } catch (err) {
      // Keep the fallback card; no need to interrupt the user.
      state.barberSheet = fallbackBarberCard(item);
    }
  }

  function fallbackBarberCard(item) {
    const sheet = item.barber_sheet;
    return {
      style_id: item.style_id,
      style_name: item.style_name,
      sides_and_back: sheet.sides_guard,
      top_and_crown: sheet.top_length,
      texture_and_technique: sheet.texture_technique,
      styling_and_finish: sheet.finish_product,
      maintenance_interval_weeks: sheet.maintenance_interval_weeks,
      summary_text: '',
    };
  }

  function renderBarberSheet(card) {
    elements.barberSheetTitle.textContent = card.style_name;
    elements.barberSides.innerHTML = withGuardTags(card.sides_and_back);
    elements.barberTop.innerHTML = withGuardTags(card.top_and_crown);
    elements.barberTechnique.textContent = card.texture_and_technique;
    elements.barberFinish.textContent = card.styling_and_finish;
    elements.barberInterval.textContent = `Every ${card.maintenance_interval_weeks} weeks`;
  }

  elements.btnBackToDetail.addEventListener('click', () => {
    showScreen(sheetOpener);
  });

  elements.btnCompareOthers.addEventListener('click', () => {
    showScreen('results');
  });

  elements.btnCopyBarber.addEventListener('click', () => {
    const item = state.selectedStyle;
    if (!item) return;

    const card = state.barberSheet || fallbackBarberCard(item);
    const summaryText =
      card.summary_text ||
      `Barber sheet: ${card.style_name}\n` +
        `• Sides & Back: ${card.sides_and_back}\n` +
        `• Top & Crown:  ${card.top_and_crown}\n` +
        `• Technique:    ${card.texture_and_technique}\n` +
        `• Product:      ${card.styling_and_finish}\n` +
        `• Maintenance:  Every ${card.maintenance_interval_weeks} weeks\n` +
        `Matched via HairSense.`;

    navigator.clipboard
      .writeText(summaryText)
      .then(() => {
        const originalText = elements.btnCopyBarber.innerHTML;
        elements.btnCopyBarber.innerHTML = '<span>Copied</span>';
        announce('Barber summary copied to clipboard.');
        setTimeout(() => {
          elements.btnCopyBarber.innerHTML = originalText;
        }, 2200);
      })
      .catch(() => {
        showError('Unable to access clipboard.');
      });
  });
})();
