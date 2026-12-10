let lang = 'lv';

const textBox = document.getElementById('text');
const button = document.getElementById('analyze');
const errorBox = document.getElementById('error');
const result = document.getElementById('result');

// language switch
for (const seg of document.querySelectorAll('.seg')) {
  seg.addEventListener('click', () => {
    for (const s of document.querySelectorAll('.seg')) {
      s.classList.remove('active');
      s.setAttribute('aria-checked', 'false');
    }
    seg.classList.add('active');
    seg.setAttribute('aria-checked', 'true');
    lang = seg.dataset.lang;
  });
}

// character counter
textBox.addEventListener('input', () => {
  document.getElementById('count').textContent = textBox.value.length.toLocaleString('en-US') + ' characters';
});

button.addEventListener('click', async () => {
  errorBox.hidden = true;
  button.disabled = true;
  button.textContent = 'Analyzing…';
  try {
    const res = await fetch('/analyze', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ text: textBox.value, lang: lang }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || 'The analysis failed. Try again in a moment.');
    show(data);
  } catch (e) {
    errorBox.textContent = e.message;
    errorBox.hidden = false;
  }
  button.disabled = false;
  button.textContent = 'Analyze text';
});

// which way a log-odds number leans
function lean(x) {
  if (x > 0.25) return { text: 'Leans AI', cls: 'ai' };
  if (x < -0.25) return { text: 'Leans human', cls: 'human' };
  return { text: 'Neutral', cls: '' };
}

function show(data) {
  const p = data.p_ai;

  // score + verdict
  document.getElementById('pct').textContent = Math.round(p * 100) + '%';
  const verdict = document.getElementById('verdict');
  if (p >= 0.7) {
    verdict.textContent = 'Likely AI-written';
    verdict.className = 'verdict ai';
  } else if (p <= 0.3) {
    verdict.textContent = 'Likely human-written';
    verdict.className = 'verdict human';
  } else {
    verdict.textContent = 'Uncertain';
    verdict.className = 'verdict unsure';
  }
  document.getElementById('marker').style.left = (p * 100) + '%';

  // the two parts of the model
  for (const [id, x] of [['text-part', data.text_part], ['feat-part', data.features_part]]) {
    const l = lean(x);
    const el = document.getElementById(id);
    el.textContent = l.text;
    el.className = l.cls;
  }
  document.getElementById('cut-note').hidden = !data.truncated;

  // one row per feature, strongest first (sorted on the server)
  const biggest = Math.max(...data.features.map(f => Math.abs(f.contribution)), 1e-6);
  const list = document.getElementById('drivers');
  list.innerHTML = '';
  for (const f of data.features) {
    const toAI = f.contribution > 0;
    const li = document.createElement('li');
    li.className = 'driver';
    li.innerHTML = '<div><h3></h3><p></p></div><div class="bar"><span></span></div>';
    li.querySelector('h3').textContent = f.name;
    li.querySelector('p').textContent =
      (f.z >= 0 ? 'Higher' : 'Lower') + ' than typical. ' + f.description;
    const bar = li.querySelector('.bar span');
    bar.className = toAI ? 'ai' : 'human';
    bar.style.width = '0%';
    list.appendChild(li);
    // half the bar track is the maximum, so the strongest feature reaches the edge
    requestAnimationFrame(() => {
      bar.style.width = (Math.abs(f.contribution) / biggest * 50) + '%';
    });
  }

  result.hidden = false;
  result.scrollIntoView({ behavior: 'smooth', block: 'start' });
}
