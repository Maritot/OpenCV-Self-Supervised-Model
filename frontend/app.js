(() => {
  const form = document.getElementById("inference-form");
  const fileInput = document.getElementById("image-input");
  const dropzone = document.getElementById("dropzone");
  const previewCard = document.getElementById("preview-card");
  const inputPreview = document.getElementById("input-preview");
  const previewFilename = document.getElementById("preview-filename");
  const clearImageBtn = document.getElementById("clear-image-btn");

  const samplesSection = document.getElementById("samples-section");
  const sampleList = document.getElementById("sample-list");

  const modelRadios = document.querySelectorAll('input[name="model_type"]');
  const checkpointSelect = document.getElementById("checkpoint-select");
  const alphaRange = document.getElementById("alpha-range");
  const alphaValue = document.getElementById("alpha-value");
  const uncertaintyRange = document.getElementById("uncertainty-range");
  const uncertaintyValue = document.getElementById("uncertainty-value");

  const submitBtn = document.getElementById("submit-btn");
  const progressBar = document.getElementById("inference-progress");
  const statusRegion = document.getElementById("status-region");
  const errorRegion = document.getElementById("error-region");

  const deviceChip = document.getElementById("device-chip");
  const resolutionChip = document.getElementById("resolution-chip");

  const emptyState = document.getElementById("empty-state");
  const resultsContent = document.getElementById("results-content");
  const resultsHeading = document.getElementById("results-heading");
  const runMeta = document.getElementById("run-meta");
  const metaModel = document.getElementById("meta-model");
  const metaLatency = document.getElementById("meta-latency");
  const metaDims = document.getElementById("meta-dims");

  const kpiTraversable = document.getElementById("kpi-traversable");
  const kpiNonTrav = document.getElementById("kpi-nontrav");
  const kpiUncertain = document.getElementById("kpi-uncertain");
  const kpiEntropy = document.getElementById("kpi-entropy");
  const kpiHighRisk = document.getElementById("kpi-highrisk");

  const imgOriginal = document.getElementById("img-original");
  const imgSemantic = document.getElementById("img-semantic");
  const imgTraversability = document.getElementById("img-traversability");
  const imgUncertainty = document.getElementById("img-uncertainty");

  const travLegendList = document.getElementById("trav-legend-list");
  const classesTbody = document.getElementById("classes-tbody");

  const zoomDialog = document.getElementById("zoom-dialog");
  const zoomDialogTitle = document.getElementById("zoom-dialog-title");
  const zoomDialogImg = document.getElementById("zoom-dialog-img");

  let selectedFile = null;
  let previewObjectUrl = null;
  let allCheckpoints = [];
  let latestImages = {};

  function showError(message) {
    errorRegion.textContent = message;
    errorRegion.hidden = false;
    statusRegion.hidden = true;
  }

  function clearError() {
    errorRegion.textContent = "";
    errorRegion.hidden = true;
  }

  function showStatus(message) {
    statusRegion.textContent = message;
    statusRegion.hidden = false;
  }

  function updateRangeProgressFallback(rangeEl) {
    if (!CSS.supports("accent-color", "auto")) {
      const min = Number(rangeEl.min || 0);
      const max = Number(rangeEl.max || 100);
      const val = Number(rangeEl.value || 0);
      const pct = ((val - min) / Math.max(1, max - min)) * 100;
      rangeEl.style.setProperty("--progress", `${pct}%`);
    }
  }

  function setSelectedFile(file) {
    if (!file) return;
    if (!file.type.startsWith("image/")) {
      showError("Please choose a valid image file (JPG, PNG, or WebP).");
      return;
    }

    clearError();
    selectedFile = file;

    if (previewObjectUrl) {
      URL.revokeObjectURL(previewObjectUrl);
    }
    previewObjectUrl = URL.createObjectURL(file);
    inputPreview.src = previewObjectUrl;
    previewFilename.textContent = file.name || "test-image.png";
    previewCard.hidden = false;
    dropzone.hidden = true;
  }

  function clearSelectedFile() {
    selectedFile = null;
    fileInput.value = "";
    if (previewObjectUrl) {
      URL.revokeObjectURL(previewObjectUrl);
      previewObjectUrl = null;
    }
    inputPreview.removeAttribute("src");
    previewCard.hidden = true;
    dropzone.hidden = false;
    fileInput.focus();
  }

  function populateCheckpoints(modelType) {
    const previousValue = checkpointSelect.value;
    checkpointSelect.replaceChildren();

    const defaultOpt = document.createElement("option");
    defaultOpt.value = "";
    defaultOpt.textContent = "Auto-select best_model.pth";
    checkpointSelect.appendChild(defaultOpt);

    const matching = allCheckpoints.filter((ckpt) => ckpt.model_type === modelType);
    for (const ckpt of matching) {
      const opt = document.createElement("option");
      opt.value = ckpt.path;
      opt.textContent = ckpt.label;
      checkpointSelect.appendChild(opt);
    }

    const untrainedOpt = document.createElement("option");
    untrainedOpt.value = "none";
    untrainedOpt.textContent = "Pretrained backbone only (untrained head)";
    checkpointSelect.appendChild(untrainedOpt);

    if ([...checkpointSelect.options].some((o) => o.value === previousValue)) {
      checkpointSelect.value = previousValue;
    }
  }

  function renderLegend(legendItems) {
    travLegendList.replaceChildren();
    for (const item of legendItems) {
      const li = document.createElement("li");
      li.className = "legend-item";

      const swatch = document.createElement("span");
      swatch.className = "swatch";
      swatch.style.backgroundColor = item.color;
      swatch.setAttribute("aria-hidden", "true");

      const textWrap = document.createElement("div");
      const title = document.createElement("strong");
      title.textContent = item.name;
      const desc = document.createElement("small");
      desc.textContent = item.description;

      textWrap.appendChild(title);
      textWrap.appendChild(desc);
      li.appendChild(swatch);
      li.appendChild(textWrap);
      travLegendList.appendChild(li);
    }
  }

  function renderClassesTable(topClasses) {
    classesTbody.replaceChildren();
    if (!topClasses || topClasses.length === 0) {
      const tr = document.createElement("tr");
      const td = document.createElement("td");
      td.colSpan = 3;
      td.textContent = "No dominant classes detected.";
      tr.appendChild(td);
      classesTbody.appendChild(tr);
      return;
    }

    for (const cls of topClasses) {
      const tr = document.createElement("tr");

      const nameTd = document.createElement("td");
      const nameWrap = document.createElement("span");
      nameWrap.className = "class-cell";
      const swatch = document.createElement("span");
      swatch.className = "swatch";
      swatch.style.backgroundColor = cls.color;
      swatch.setAttribute("aria-hidden", "true");
      const label = document.createElement("span");
      label.textContent = cls.name;
      nameWrap.appendChild(swatch);
      nameWrap.appendChild(label);
      nameTd.appendChild(nameWrap);

      const travTd = document.createElement("td");
      travTd.textContent = cls.traversability;

      const pctTd = document.createElement("td");
      pctTd.textContent = `${cls.pct.toFixed(1)}%`;

      tr.appendChild(nameTd);
      tr.appendChild(travTd);
      tr.appendChild(pctTd);
      classesTbody.appendChild(tr);
    }
  }

  async function loadMetadata() {
    try {
      const res = await fetch("/api/metadata");
      if (!res.ok) throw new Error("Failed to load server metadata.");
      const data = await res.json();

      deviceChip.textContent = `Device: ${data.device}`;
      resolutionChip.textContent = `Input: ${data.input_size[0]} × ${data.input_size[1]}`;
      allCheckpoints = data.checkpoints || [];

      const activeModel = document.querySelector('input[name="model_type"]:checked')?.value || "dinov2";
      populateCheckpoints(activeModel);
      renderLegend(data.traversability_legend || []);

      if (data.samples && data.samples.length > 0) {
        samplesSection.hidden = false;
        sampleList.replaceChildren();
        for (const sample of data.samples) {
          const btn = document.createElement("button");
          btn.type = "button";
          btn.className = "sample-btn";
          btn.textContent = sample.label;
          btn.addEventListener("click", async () => {
            try {
              clearError();
              showStatus(`Loading sample ${sample.label}…`);
              const imgRes = await fetch(sample.url);
              if (!imgRes.ok) throw new Error("Could not fetch sample image.");
              const blob = await imgRes.blob();
              const file = new File([blob], sample.id.split("/").pop() || "sample.jpg", {
                type: blob.type || "image/jpeg",
              });
              setSelectedFile(file);
              showStatus(`Sample loaded: ${file.name}. Click Run Traversability Analysis.`);
            } catch (err) {
              showError(err.message);
            }
          });
          sampleList.appendChild(btn);
        }
      }
    } catch (err) {
      deviceChip.textContent = "Device: Unavailable";
      showError(`Backend connection failed: ${err.message}`);
    }
  }

  // File input & drag-and-drop listeners
  fileInput.addEventListener("change", () => {
    if (fileInput.files && fileInput.files[0]) {
      setSelectedFile(fileInput.files[0]);
    }
  });

  clearImageBtn.addEventListener("click", clearSelectedFile);

  ["dragenter", "dragover"].forEach((evt) => {
    dropzone.addEventListener(evt, (e) => {
      e.preventDefault();
      dropzone.classList.add("is-dragover");
    });
  });

  ["dragleave", "drop"].forEach((evt) => {
    dropzone.addEventListener(evt, (e) => {
      e.preventDefault();
      dropzone.classList.remove("is-dragover");
    });
  });

  dropzone.addEventListener("drop", (e) => {
    const file = e.dataTransfer?.files?.[0];
    if (file) {
      setSelectedFile(file);
    }
  });

  // Clipboard paste support
  document.addEventListener("paste", (e) => {
    const items = e.clipboardData?.items;
    if (!items) return;
    for (const item of items) {
      if (item.type.startsWith("image/")) {
        const file = item.getAsFile();
        if (file) {
          setSelectedFile(file);
          showStatus("Pasted image from clipboard. Ready to test.");
        }
        break;
      }
    }
  });

  // Model selection & slider outputs
  modelRadios.forEach((radio) => {
    radio.addEventListener("change", (e) => {
      populateCheckpoints(e.target.value);
    });
  });

  alphaRange.addEventListener("input", () => {
    alphaValue.textContent = `${alphaRange.value}%`;
    updateRangeProgressFallback(alphaRange);
  });

  uncertaintyRange.addEventListener("input", () => {
    uncertaintyValue.textContent = (Number(uncertaintyRange.value) / 100).toFixed(2);
    updateRangeProgressFallback(uncertaintyRange);
  });

  // Submit form for prediction
  form.addEventListener("submit", async (e) => {
    e.preventDefault();
    clearError();

    if (!selectedFile) {
      showError("Please select, drop, or paste a test image before running analysis.");
      fileInput.focus();
      return;
    }

    const activeModel = document.querySelector('input[name="model_type"]:checked')?.value || "dinov2";
    const formData = new FormData();
    formData.append("file", selectedFile);
    formData.append("model_type", activeModel);
    if (checkpointSelect.value) {
      formData.append("checkpoint_path", checkpointSelect.value);
    }
    formData.append("alpha", (Number(alphaRange.value) / 100).toFixed(2));
    formData.append("uncertainty_threshold", (Number(uncertaintyRange.value) / 100).toFixed(2));

    submitBtn.disabled = true;
    progressBar.hidden = false;
    showStatus(`Running ${activeModel.toUpperCase()} inference…`);

    try {
      const response = await fetch("/api/predict", {
        method: "POST",
        body: formData,
      });

      const payload = await response.json();
      if (!response.ok) {
        throw new Error(payload.detail || "Inference request failed.");
      }

      latestImages = payload.images;
      imgOriginal.src = payload.images.original;
      imgSemantic.src = payload.images.semantic_overlay;
      imgTraversability.src = payload.images.traversability_overlay;
      imgUncertainty.src = payload.images.uncertainty_overlay;

      kpiTraversable.textContent = `${payload.stats.traversable_pct}%`;
      kpiNonTrav.textContent = `${payload.stats.non_traversable_pct}%`;
      kpiUncertain.textContent = `${payload.stats.uncertain_pct}%`;
      kpiEntropy.textContent = payload.stats.mean_uncertainty.toFixed(3);
      kpiHighRisk.textContent = `${payload.stats.high_risk_pct}%`;

      metaModel.textContent = `Weights: ${payload.checkpoint_used}`;
      metaLatency.textContent = `Inference: ${payload.inference_ms} ms (${payload.device})`;
      metaDims.textContent = `Original: ${payload.original_dimensions.width}×${payload.original_dimensions.height}`;

      renderClassesTable(payload.top_classes);

      emptyState.hidden = true;
      resultsContent.hidden = false;
      runMeta.hidden = false;

      showStatus(`Analysis complete in ${payload.inference_ms} ms.`);
      resultsHeading.focus();
    } catch (err) {
      showError(err.message || "Unexpected error during inference.");
    } finally {
      submitBtn.disabled = false;
      progressBar.hidden = true;
    }
  });

  // Zoom / Inspect modal dialog handlers
  document.querySelectorAll(".zoom-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const panelKey = btn.dataset.panel;
      const panelTitle = btn.dataset.title || "Image Inspection";
      const src = latestImages[panelKey];
      if (!src) return;
      zoomDialogTitle.textContent = panelTitle;
      zoomDialogImg.src = src;
      zoomDialogImg.alt = panelTitle;
      zoomDialog.showModal();
    });
  });

  updateRangeProgressFallback(alphaRange);
  updateRangeProgressFallback(uncertaintyRange);
  loadMetadata();
})();
