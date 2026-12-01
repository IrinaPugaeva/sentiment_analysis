
const EXPLAIN_MAX_WORDS = 40;

function countWords(text) {
    const trimmed = text.trim();
    return trimmed ? trimmed.split(/\s+/).length : 0;
}

function updateWordCount() {
    const words = countWords(document.getElementById('text').value);
    const countEl = document.getElementById('wordCount');
    const badgeEl = document.getElementById('wordLimitBadge');

    countEl.innerText = words + (words === 1 ? ' word' : ' words');
    if (words > EXPLAIN_MAX_WORDS) {
        badgeEl.className = 'word-limit-badge over';
        badgeEl.innerText = `Explain covers first ${EXPLAIN_MAX_WORDS} of ${words} words`;
    } else {
        badgeEl.className = 'word-limit-badge';
        badgeEl.innerText = `Explain covers up to ${EXPLAIN_MAX_WORDS} words`;
    }
}

function renderResult(resultEl, data) {
    resultEl.innerHTML = '';

    const isPos = data.sentiment === 'positive';
    const pct = (data.confidence * 100).toFixed(1);
    resultEl.className = isPos ? 'positive' : 'negative';

    const mainEl = document.createElement('div');
    mainEl.className = 'result-main';
    mainEl.textContent = data.label;

    const confEl = document.createElement('div');
    confEl.className = 'result-confidence';
    confEl.textContent = 'Confidence: ' + pct + '%';

    resultEl.appendChild(mainEl);
    resultEl.appendChild(confEl);

    // Show Positive vs Negative probability split bar when available
    if (data.probabilities) {
        const posProb = Number(data.probabilities['Positive review'] ?? (isPos ? data.confidence : 1 - data.confidence));
        const negProb = Number(data.probabilities['Negative review'] ?? (isPos ? 1 - data.confidence : data.confidence));
        const posPct = (posProb * 100).toFixed(1);
        const negPct = (negProb * 100).toFixed(1);

        const probSection = document.createElement('div');
        probSection.className = 'prob-section';

        const labels = document.createElement('div');
        labels.className = 'prob-labels';

        const posLabel = document.createElement('span');
        posLabel.textContent = 'Positive: ' + posPct + '%';
        const negLabel = document.createElement('span');
        negLabel.textContent = 'Negative: ' + negPct + '%';
        labels.appendChild(posLabel);
        labels.appendChild(negLabel);

        const bar = document.createElement('div');
        bar.className = 'prob-bar';

        const posFill = document.createElement('div');
        posFill.className = 'prob-fill-pos';
        posFill.style.width = posPct + '%';

        const negFill = document.createElement('div');
        negFill.className = 'prob-fill-neg';
        negFill.style.width = negPct + '%';

        bar.appendChild(posFill);
        bar.appendChild(negFill);

        probSection.appendChild(labels);
        probSection.appendChild(bar);
        resultEl.appendChild(probSection);
    }
}

function renderExplanation(box, data) {
    box.className = '';
    box.innerHTML = '';

    const header = document.createElement('div');
    header.className = 'explain-header';

    const title = document.createElement('span');
    title.className = 'explain-title';
    title.textContent = 'Word Impact';

    const legend = document.createElement('div');
    legend.className = 'explain-legend';
    legend.innerHTML =
        '<span class="legend-item"><span class="legend-swatch pos"></span>Positive</span>' +
        '<span class="legend-item"><span class="legend-swatch neg"></span>Negative</span>';

    header.appendChild(title);
    header.appendChild(legend);
    box.appendChild(header);

    if (data.truncated) {
        const notice = document.createElement('div');
        notice.className = 'explain-truncated';
        const explained = data.explained_words || EXPLAIN_MAX_WORDS;
        notice.textContent = `Showing word impact for the first ${explained} of ${data.word_count} words.`;
        box.appendChild(notice);
    }

    const wordsEl = document.createElement('div');
    wordsEl.className = 'explain-words';

    if (Array.isArray(data.words) && data.words.length > 0) {
        data.words.forEach((item, index) => {
            if (index > 0) {
                wordsEl.appendChild(document.createTextNode(' '));
            }

            if (item.direction === 'neutral') {
                wordsEl.appendChild(document.createTextNode(item.word));
                return;
            }

            const span = document.createElement('span');
            span.className = 'word-chip';
            span.textContent = item.word;

            const alpha = Math.min(0.95, 0.35 + item.strength * 0.6).toFixed(2);
            const rgb = item.direction === 'positive' ? '92, 214, 92' : '255, 107, 107';
            span.style.background = `rgba(${rgb}, ${alpha})`;

            const sign = item.impact >= 0 ? '+' : '';
            const dirText = item.direction === 'positive' ? 'pushes positive' : 'pushes negative';
            span.title = `Impact: ${sign}${item.impact.toFixed(2)} (${dirText})`;

            wordsEl.appendChild(span);
        });
    } else {
        // Fallback to server-escaped HTML if structured word scores are not provided
        wordsEl.innerHTML = data.html;
    }

    if (data.truncated) {
        wordsEl.appendChild(document.createTextNode(' ...'));
    }

    box.appendChild(wordsEl);

    const note = document.createElement('div');
    note.className = 'explain-note';
    note.textContent = 'Hover highlighted words to inspect impact score. Unhighlighted words had minimal effect.';
    box.appendChild(note);
}

async function submitText() {
    const textEl = document.getElementById('text');
    const btn = document.getElementById('btn');
    const explainBtn = document.getElementById('explainBtn');
    const resultEl = document.getElementById('result');
    const explainEl = document.getElementById('explain');

    const text = textEl.value.trim();

    // Always reset any previous explanation when analysing sentiment
    explainEl.className = 'hidden';
    explainEl.innerHTML = '';

    if (!text) {
        resultEl.className = 'error';
        resultEl.innerText = 'Please type a review first.';
        return;
    }

    btn.disabled = true;
    explainBtn.disabled = true;
    btn.innerText = 'Analysing...';
    resultEl.className = 'hidden';

    try {
        const res = await fetch('/api/predict', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ text })
        });
        const data = await res.json();

        if (data.error) {
            resultEl.className = 'error';
            resultEl.innerText = 'Error: ' + data.error;
            return;
        }

        renderResult(resultEl, data);
    } catch (err) {
        resultEl.className = 'error';
        resultEl.innerText = 'Request failed. Please check that the server (main.py) is running.';
    } finally {
        btn.disabled = false;
        explainBtn.disabled = false;
        btn.innerText = 'Analyse Sentiment';
    }
}

async function explainText() {
    const textEl = document.getElementById('text');
    const btn = document.getElementById('btn');
    const explainBtn = document.getElementById('explainBtn');
    const resultEl = document.getElementById('result');
    const box = document.getElementById('explain');

    const text = textEl.value.trim();

    if (!text) {
        resultEl.className = 'error';
        resultEl.innerText = 'Please type a review first.';
        box.className = 'hidden';
        box.innerHTML = '';
        return;
    }

    btn.disabled = true;
    explainBtn.disabled = true;
    explainBtn.innerText = 'Explaining...';
    resultEl.className = 'hidden';
    box.className = 'hidden';
    box.innerHTML = '';

    try {
        // 1. Run sentiment prediction first so the result appears right away
        const predRes = await fetch('/api/predict', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ text })
        });
        const predData = await predRes.json();

        if (predData.error) {
            resultEl.className = 'error';
            resultEl.innerText = 'Error: ' + predData.error;
            return;
        }

        renderResult(resultEl, predData);

        // 2. Run word-impact explanation
        const expRes = await fetch('/api/explain', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ text })
        });
        const expData = await expRes.json();

        if (expData.error) {
            box.className = 'error';
            box.innerText = expData.error;
        } else {
            renderExplanation(box, expData);
        }
    } catch (err) {
        if (resultEl.className === 'hidden') {
            resultEl.className = 'error';
            resultEl.innerText = 'Request failed. Please check that the server (main.py) is running.';
        } else {
            box.className = 'error';
            box.innerText = 'Request failed. Please check that the server (main.py) is running.';
        }
    } finally {
        btn.disabled = false;
        explainBtn.disabled = false;
        explainBtn.innerText = 'Explain Words';
    }
}

const textareaEl = document.getElementById('text');
textareaEl.addEventListener('input', updateWordCount);

// Ctrl+Enter (or Cmd+Enter on a Mac) also sends the review
textareaEl.addEventListener('keydown', (e) => {
    if ((e.metaKey || e.ctrlKey) && e.key === 'Enter') {
        submitText();
    }
});

updateWordCount();
