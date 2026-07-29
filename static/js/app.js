document.addEventListener('DOMContentLoaded', () => {
    loadMetrics();
});

async function loadMetrics() {
    const grid = document.getElementById('modelsGrid');
    try {
        const res = await fetch('/api/metrics');
        if (!res.ok) throw new Error('Failed to load metrics');
        const data = await res.json();
        
        const models = data.models_performance || {};
        const champion = data.best_model_name;

        grid.innerHTML = '';
        Object.entries(models).forEach(([name, perf]) => {
            const isChamp = (name === champion);
            const box = document.createElement('div');
            box.className = `model-box ${isChamp ? 'champion' : ''}`;

            box.innerHTML = `
                <div class="model-name">
                    <span>${name}</span>
                    ${isChamp ? '<span class="champion-tag"><i class="fa-solid fa-crown"></i> Best</span>' : ''}
                </div>
                <div class="metric-row">
                    <span>Accuracy:</span>
                    <span class="metric-val">${perf.accuracy}%</span>
                </div>
                <div class="metric-row">
                    <span>F1-Score:</span>
                    <span class="metric-val">${perf.f1_score}%</span>
                </div>
                <div class="metric-row">
                    <span>Precision:</span>
                    <span class="metric-val">${perf.precision}%</span>
                </div>
                <div class="metric-row">
                    <span>Recall:</span>
                    <span class="metric-val">${perf.recall}%</span>
                </div>
            `;
            grid.appendChild(box);
        });
    } catch (err) {
        console.error('Error loading metrics:', err);
        grid.innerHTML = '<div class="model-box">Metrics active in model backend.</div>';
    }
}

async function loadSample(sampleId) {
    try {
        const res = await fetch('/api/samples');
        const samples = await res.json();
        const sample = samples.find(s => s.id === sampleId);

        if (sample) {
            document.getElementById('newsTitle').value = sample.title;
            document.getElementById('newsText').value = sample.text;
            
            // Auto submit for fast demo UX
            document.getElementById('predictionForm').requestSubmit();
        }
    } catch (err) {
        console.error('Failed to load sample:', err);
    }
}

function clearForm() {
    document.getElementById('newsTitle').value = '';
    document.getElementById('newsText').value = '';
    document.getElementById('resultsSection').classList.add('hidden');
}

async function analyzeNews(event) {
    event.preventDefault();

    const title = document.getElementById('newsTitle').value;
    const text = document.getElementById('newsText').value;
    const submitBtn = document.getElementById('submitBtn');
    const btnText = document.getElementById('btnText');
    const btnSpinner = document.getElementById('btnSpinner');
    const resultsSection = document.getElementById('resultsSection');

    if (!text.trim()) {
        alert('Please enter article content to analyze.');
        return;
    }

    // UI Loading state
    submitBtn.disabled = true;
    btnText.style.display = 'none';
    btnSpinner.classList.remove('hidden');

    try {
        const res = await fetch('/predict', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json'
            },
            body: JSON.stringify({ title, text })
        });

        const data = await res.json();

        if (!res.ok) {
            alert(data.error || 'Error processing text');
            return;
        }

        renderResults(data);
    } catch (err) {
        alert('Network error communicating with ML backend: ' + err.message);
    } finally {
        submitBtn.disabled = false;
        btnText.style.display = 'inline-flex';
        btnSpinner.classList.add('hidden');
    }
}

function renderResults(data) {
    const resultsSection = document.getElementById('resultsSection');
    resultsSection.classList.remove('hidden');

    // Smooth scroll to results
    resultsSection.scrollIntoView({ behavior: 'smooth', block: 'center' });

    // Verdict elements
    const isReal = data.is_real;
    const banner = document.getElementById('verdictBanner');
    const verdictIcon = document.getElementById('verdictIcon');
    const verdictText = document.getElementById('verdictText');
    const riskBadge = document.getElementById('riskBadge');

    if (isReal) {
        banner.className = 'verdict-banner real';
        verdictIcon.className = 'fa-solid fa-circle-check';
        verdictText.textContent = 'REAL & LEGITIMATE NEWS';
        riskBadge.className = 'risk-badge real';
        riskBadge.textContent = data.risk_level;
    } else {
        banner.className = 'verdict-banner fake';
        verdictIcon.className = 'fa-solid fa-triangle-exclamation';
        verdictText.textContent = 'FAKE / SUSPICIOUS NEWS';
        riskBadge.className = 'risk-badge fake';
        riskBadge.textContent = data.risk_level;
    }

    // Gauge Update
    const realProb = data.real_probability;
    const gaugeValue = document.getElementById('gaugeValue');
    const gaugeFill = document.getElementById('gaugeFill');

    gaugeValue.textContent = `${realProb}%`;

    // SVG Circumference calculation for semi-circle (Arc radius r=40, arc length = PI * 40 ≈ 125.6)
    const arcLength = 125.6;
    const dashOffset = arcLength - (arcLength * (realProb / 100));
    gaugeFill.style.strokeDashoffset = dashOffset;
    gaugeFill.style.stroke = isReal ? 'var(--success)' : 'var(--danger)';

    // Progress Bars
    document.getElementById('realProbText').textContent = `${data.real_probability}%`;
    document.getElementById('realProbBar').style.width = `${data.real_probability}%`;

    document.getElementById('fakeProbText').textContent = `${data.fake_probability}%`;
    document.getElementById('fakeProbBar').style.width = `${data.fake_probability}%`;

    // Keywords Tags
    const keywordsList = document.getElementById('keywordsList');
    keywordsList.innerHTML = '';

    if (data.key_terms && data.key_terms.length > 0) {
        data.key_terms.forEach(term => {
            const tag = document.createElement('span');
            tag.className = 'keyword-tag';
            tag.textContent = `#${term}`;
            keywordsList.appendChild(tag);
        });
    } else {
        keywordsList.innerHTML = '<span style="color:var(--text-muted); font-size:0.85rem;">No distinct TF-IDF keywords found</span>';
    }
}
