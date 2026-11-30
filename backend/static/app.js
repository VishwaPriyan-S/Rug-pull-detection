/**
 * RugShield AI — Frontend Logic
 * Stage 1: Tabular + LightGBM Rug Pull Detector
 */

document.addEventListener('DOMContentLoaded', () => {
  // Elements
  const analyzeForm = document.getElementById('analyzeForm');
  const tokenInput = document.getElementById('tokenAddressInput');
  const clearBtn = document.getElementById('clearBtn');
  const submitBtn = document.getElementById('submitBtn');
  const pipelineProgress = document.getElementById('pipelineProgress');
  const errorBanner = document.getElementById('errorBanner');
  const errorMessage = document.getElementById('errorMessage');
  const resultsSection = document.getElementById('resultsSection');

  // Status pills
  const dataModeLabel = document.getElementById('dataModeLabel');
  const dataModePill = document.getElementById('dataModePill');

  // Hero Card Elements
  const heroCard = document.getElementById('heroCard');
  const resultAddress = document.getElementById('resultAddress');
  const copyAddressBtn = document.getElementById('copyAddressBtn');
  const etherscanLink = document.getElementById('etherscanLink');
  const resultModeTag = document.getElementById('resultModeTag');
  const contractAgeTag = document.getElementById('contractAgeTag');
  const riskExplanation = document.getElementById('riskExplanation');
  const gaugeCircle = document.getElementById('gaugeCircle');
  const gaugePercent = document.getElementById('gaugePercent');
  const riskLevelBadge = document.getElementById('riskLevelBadge');

  // Technical & JSON
  const rawJsonCode = document.getElementById('rawJsonCode');
  const jsonToggle = document.getElementById('jsonToggle');
  const jsonBody = document.getElementById('jsonBody');

  // Metric displays
  const metricAccuracy = document.getElementById('metricAccuracy');
  const metricPrAuc = document.getElementById('metricPrAuc');
  const metricPrecision = document.getElementById('metricPrecision');
  const metricRecall = document.getElementById('metricRecall');

  // Gauge circumference for r=68 is 2 * PI * 68 = ~427.26
  const GAUGE_CIRCUMFERENCE = 427.26;

  // -------------------------------------------------------------------------
  // Initialize & Health Check
  // -------------------------------------------------------------------------
  async function checkSystemHealth() {
    try {
      const res = await fetch('/health');
      if (res.ok) {
        const data = await res.json();
        if (data.data_mode === 'REAL_BLOCKCHAIN') {
          dataModeLabel.textContent = 'Etherscan V2 (Mainnet)';
          dataModePill.querySelector('.status-dot').className = 'status-dot green';
        } else {
          dataModeLabel.textContent = 'Demo Mode (Mock Data)';
          dataModePill.querySelector('.status-dot').className = 'status-dot amber';
        }
      }
    } catch (e) {
      dataModeLabel.textContent = 'API Offline';
      dataModePill.querySelector('.status-dot').className = 'status-dot amber';
    }

    try {
      const statusRes = await fetch('/model/status');
      if (statusRes.ok) {
        const statusData = await statusRes.json();
        if (statusData.schema && statusData.schema.metrics) {
          updateModelMetrics(statusData.schema.metrics);
        }
      }
    } catch (e) {
      console.warn('Could not load model status:', e);
    }
  }

  checkSystemHealth();

  // -------------------------------------------------------------------------
  // Input Handling & Presets
  // -------------------------------------------------------------------------
  tokenInput.addEventListener('input', () => {
    clearBtn.style.display = tokenInput.value ? 'block' : 'none';
  });

  clearBtn.addEventListener('click', () => {
    tokenInput.value = '';
    clearBtn.style.display = 'none';
    tokenInput.focus();
  });

  // Preset buttons
  document.querySelectorAll('.preset-btn').forEach(btn => {
    btn.addEventListener('click', () => {
      const address = btn.getAttribute('data-address');
      if (address) {
        tokenInput.value = address;
        clearBtn.style.display = 'block';
        analyzeForm.dispatchEvent(new Event('submit'));
      }
    });
  });

  // Copy address
  copyAddressBtn.addEventListener('click', () => {
    const text = resultAddress.textContent;
    if (text && text !== '0x...') {
      navigator.clipboard.writeText(text).then(() => {
        const originalTitle = copyAddressBtn.getAttribute('title');
        copyAddressBtn.setAttribute('title', 'Copied!');
        setTimeout(() => copyAddressBtn.setAttribute('title', originalTitle), 1800);
      });
    }
  });

  // JSON Accordion Toggle
  jsonToggle.addEventListener('click', () => {
    jsonToggle.classList.toggle('open');
    jsonBody.classList.toggle('hidden');
  });

  // -------------------------------------------------------------------------
  // Analysis Form Submission
  // -------------------------------------------------------------------------
  analyzeForm.addEventListener('submit', async (e) => {
    e.preventDefault();

    let address = tokenInput.value.trim();
    if (!address) return;

    if (!address.startsWith('0x')) {
      address = '0x' + address;
    }

    if (address.length < 10) {
      showError('Please enter a valid Ethereum contract address (e.g., 0x1f9840...)');
      return;
    }

    // Reset UI
    hideError();
    resultsSection.classList.add('hidden');
    startPipelineProgress();

    try {
      const response = await fetch('/analyze', {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          'Accept': 'application/json'
        },
        body: JSON.stringify({ token_address: address })
      });

      if (!response.ok) {
        const errorData = await response.json().catch(() => ({}));
        throw new Error(errorData.detail || `Analysis failed with HTTP status ${response.status}`);
      }

      const result = await response.json();
      completePipelineProgress();
      setTimeout(() => {
        pipelineProgress.classList.add('hidden');
        renderResults(result);
      }, 600);

    } catch (err) {
      stopPipelineProgress();
      showError(err.message || 'Network error or backend unavailable.');
    }
  });

  // -------------------------------------------------------------------------
  // Stepper Animation
  // -------------------------------------------------------------------------
  let stepTimer = null;

  function startPipelineProgress() {
    submitBtn.disabled = true;
    submitBtn.classList.add('loading');
    pipelineProgress.classList.remove('hidden');

    const step1 = document.getElementById('pipeStep1');
    const step2 = document.getElementById('pipeStep2');
    const step3 = document.getElementById('pipeStep3');

    step1.className = 'track-step active';
    step2.className = 'track-step';
    step3.className = 'track-step';

    stepTimer = setTimeout(() => {
      step1.className = 'track-step done';
      step2.className = 'track-step active';
      stepTimer = setTimeout(() => {
        step2.className = 'track-step done';
        step3.className = 'track-step active';
      }, 1200);
    }, 1200);
  }

  function completePipelineProgress() {
    clearTimeout(stepTimer);
    document.getElementById('pipeStep1').className = 'track-step done';
    document.getElementById('pipeStep2').className = 'track-step done';
    document.getElementById('pipeStep3').className = 'track-step done';
    submitBtn.disabled = false;
    submitBtn.classList.remove('loading');
  }

  function stopPipelineProgress() {
    clearTimeout(stepTimer);
    pipelineProgress.classList.add('hidden');
    submitBtn.disabled = false;
    submitBtn.classList.remove('loading');
  }

  // -------------------------------------------------------------------------
  // Render Results
  // -------------------------------------------------------------------------
  function renderResults(data) {
    resultsSection.classList.remove('hidden');

    // Token meta
    resultAddress.textContent = data.token_address;
    etherscanLink.href = `https://etherscan.io/address/${data.token_address}`;
    resultModeTag.textContent = data.data_mode === 'REAL_BLOCKCHAIN' ? 'REAL ETHERSCAN DATA' : 'MOCK DEMO DATA';

    const features = data.features || {};

    // Contract Age
    const ageDays = features.contract_age_days;
    if (ageDays !== null && ageDays !== undefined && ageDays >= 0) {
      contractAgeTag.textContent = `Age: ${ageDays < 1 ? '<1 day' : ageDays.toFixed(1) + ' days'}`;
    } else {
      contractAgeTag.textContent = 'Age: Unknown';
    }

    // Risk Score & Level
    const prob = data.rug_pull_probability !== undefined ? data.rug_pull_probability : 0.0;
    const percent = Math.round(prob * 100);
    const riskLevel = data.risk_level || 'UNKNOWN';

    // Animate Gauge
    animateGauge(percent, riskLevel);

    // Update Hero Card Theme
    heroCard.className = 'result-hero-card';
    riskLevelBadge.className = 'risk-badge';

    if (riskLevel === 'LOW') {
      heroCard.classList.add('risk-low');
      riskLevelBadge.classList.add('low');
      riskLevelBadge.textContent = 'LOW RISK';
      riskExplanation.innerHTML = `
        <strong>Safety Analysis:</strong> Token demonstrates distributed ownership, low holder concentration, 
        and no malicious mint functions. Verified legitimate behavior during initial deployment window.
      `;
    } else if (riskLevel === 'MEDIUM') {
      heroCard.classList.add('risk-med');
      riskLevelBadge.classList.add('med');
      riskLevelBadge.textContent = 'MEDIUM RISK';
      riskExplanation.innerHTML = `
        <strong>Caution Advised:</strong> Token exhibits borderline metrics (e.g. moderate concentration or newly created deployer wallet). 
        Monitor on-chain liquidity depth before providing capital.
      `;
    } else {
      heroCard.classList.add('risk-high');
      riskLevelBadge.classList.add('high');
      riskLevelBadge.textContent = 'HIGH RISK';
      riskExplanation.innerHTML = `
        <strong>Critical Warning:</strong> Token demonstrates severe rug-pull risk indicators. 
        High supply concentration, abnormal early transfer behavior, or suspicious deployer patterns detected.
      `;
    }

    if (data.note) {
      riskExplanation.innerHTML += `<div style="margin-top: 8px; color: #fbbf24; font-size: 0.82rem;">${escapeHtml(data.note)}</div>`;
    }

    // Render Feature Cards
    renderFeatureCards(features);

    // Model metrics if available
    if (data.model_metrics) {
      updateModelMetrics(data.model_metrics);
    }

    // Raw JSON
    rawJsonCode.textContent = JSON.stringify(data, null, 2);

    // Smooth scroll into results
    resultsSection.scrollIntoView({ behavior: 'smooth', block: 'start' });
  }

  // -------------------------------------------------------------------------
  // Gauge Animation
  // -------------------------------------------------------------------------
  function animateGauge(percent, riskLevel) {
    gaugePercent.textContent = `${percent}%`;

    // Calculate stroke offset
    const offset = GAUGE_CIRCUMFERENCE - (percent / 100) * GAUGE_CIRCUMFERENCE;
    gaugeCircle.style.strokeDashoffset = offset;

    if (riskLevel === 'LOW') {
      gaugeCircle.style.stroke = 'var(--risk-low)';
    } else if (riskLevel === 'MEDIUM') {
      gaugeCircle.style.stroke = 'var(--risk-med)';
    } else {
      gaugeCircle.style.stroke = 'var(--risk-high)';
    }
  }

  // -------------------------------------------------------------------------
  // Feature Cards Rendering
  // -------------------------------------------------------------------------
  function renderFeatureCards(f) {
    // 1. Holder Concentration
    setCardValue('featConcentration', 'featConcentrationPill', f.holder_concentration, {
      format: (v) => `${(v * 100).toFixed(1)}%`,
      pill: (v) => v > 0.8 ? ['danger', 'Extreme Concentration'] : (v > 0.5 ? ['warning', 'Moderate'] : ['safe', 'Distributed']),
      fallback: 'N/A'
    });

    // 2. Gini Coefficient
    setCardValue('featGini', 'featGiniPill', f.gini_coefficient, {
      format: (v) => v.toFixed(3),
      pill: (v) => v > 0.85 ? ['danger', 'High Inequality'] : (v > 0.7 ? ['warning', 'Elevated'] : ['safe', 'Balanced']),
      fallback: 'N/A'
    });

    // 3. Transfers
    setCardValue('featTransfers', 'featTransfersPill', f.num_transfers, {
      format: (v) => Math.round(v).toLocaleString(),
      pill: (v) => v > 50 ? ['safe', 'Active Volume'] : ['warning', 'Low Activity'],
      fallback: '0'
    });

    // 4. Unique Holders
    setCardValue('featHolders', 'featHoldersPill', f.num_unique_holders, {
      format: (v) => Math.round(v).toLocaleString(),
      pill: (v) => v > 20 ? ['safe', 'Broad Base'] : ['warning', 'Few Holders'],
      fallback: '0'
    });

    // 5. Deployer Tx Count
    setCardValue('featDeployer', 'featDeployerPill', f.deployer_tx_count, {
      format: (v) => Math.round(v).toLocaleString(),
      pill: (v) => v > 15 ? ['safe', 'Established Wallet'] : (v > 2 ? ['warning', 'Active'] : ['danger', 'Fresh Wallet']),
      fallback: '0'
    });

    // 6. Mint Flag
    setCardValue('featMint', 'featMintPill', f.mint_flag, {
      format: (v) => v === 1 ? 'Detected' : 'No Minting',
      pill: (v) => v === 1 ? ['danger', 'Warning'] : ['safe', 'Clean ABI'],
      fallback: 'Not Verified'
    });

    // 7. Pause Flag
    setCardValue('featPause', 'featPausePill', f.pause_flag, {
      format: (v) => v === 1 ? 'Callable' : 'No Pause',
      pill: (v) => v === 1 ? ['warning', 'Freeze Risk'] : ['safe', 'Immutable'],
      fallback: 'Not Verified'
    });

    // 8. Contract Age
    setCardValue('featAge', 'featAgePill', f.contract_age_days, {
      format: (v) => v < 1 ? '< 1 day' : `${v.toFixed(1)} days`,
      pill: (v) => v > 30 ? ['safe', 'Mature Contract'] : (v > 2 ? ['warning', 'Recent'] : ['danger', 'New Contract']),
      fallback: 'Unknown'
    });

    // 9. Avg Tx Value
    setCardValue('featAvgTx', 'featAvgTxPill', f.avg_tx_value_eth, {
      format: (v) => `${v.toFixed(3)} ETH`,
      pill: () => ['safe', 'Standard'],
      fallback: '0 ETH'
    });

    // 10. Unique Senders
    setCardValue('featSenders', 'featSendersPill', f.num_unique_senders, {
      format: (v) => Math.round(v).toLocaleString(),
      pill: (v) => v > 5 ? ['safe', 'Multi-Sender'] : ['warning', 'Few Senders'],
      fallback: '0'
    });

    // 11 & 12. LP Lock & Velocity (Stubs for Stage 2)
    document.getElementById('featLpLock').textContent = f.lp_lock_status !== null && f.lp_lock_status !== undefined ? f.lp_lock_status : 'Stage 2 Stub';
    document.getElementById('featLiquidityVelocity').textContent = f.liquidity_removal_velocity !== null && f.liquidity_removal_velocity !== undefined ? f.liquidity_removal_velocity : 'Stage 2 Stub';
  }

  function setCardValue(valId, pillId, val, options) {
    const valElem = document.getElementById(valId);
    const pillElem = document.getElementById(pillId);
    if (!valElem || !pillElem) return;

    if (val === null || val === undefined || val === -1.0) {
      valElem.textContent = options.fallback;
      pillElem.className = 'feature-pill';
      pillElem.textContent = 'Not Available';
    } else {
      valElem.textContent = options.format(val);
      const [type, text] = options.pill(val);
      pillElem.className = `feature-pill ${type}`;
      pillElem.textContent = text;
    }
  }

  function updateModelMetrics(m) {
    if (metricAccuracy && m.accuracy !== undefined) {
      metricAccuracy.textContent = `${(m.accuracy * 100).toFixed(1)}%`;
    }
    if (metricPrAuc && m.pr_auc !== undefined) {
      metricPrAuc.textContent = m.pr_auc.toFixed(3);
    }
    if (metricPrecision && m.precision !== undefined) {
      metricPrecision.textContent = `${(m.precision * 100).toFixed(1)}%`;
    }
    if (metricRecall && m.recall !== undefined) {
      metricRecall.textContent = `${(m.recall * 100).toFixed(1)}%`;
    }
  }

  // -------------------------------------------------------------------------
  // Helpers
  // -------------------------------------------------------------------------
  function showError(msg) {
    errorMessage.textContent = msg;
    errorBanner.classList.remove('hidden');
    errorBanner.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
  }

  function hideError() {
    errorBanner.classList.add('hidden');
  }

  function escapeHtml(str) {
    return str.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
  }
});
