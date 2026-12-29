(() => {
  'use strict';
  const selector = document.querySelector('#ci-choice');
  const caption = document.querySelector('#ci-caption');
  const baseCaption = caption.textContent;
  const span = {{ span }};
  const notes = {
    ci: baseCaption,
    joint_ci:'先在层内重抽配对任务，再重抽配对训练种子。同一抽样中的所有方案共享任务下标与种子下标。只有三个训练种子，不能据此精确估计重新训练的不确定性。',
    blocks:'ALFWorld 按相同任务目录、WebShop 按同一目标商品、ScienceWorld 按任务类型整组抽样。此项补充检查保留了同一组内的相关结构。'
  };
  function showBounds(key) {
    document.querySelectorAll('.intervals .interval i').forEach(mark => {
      const [lo, hi] = JSON.parse(mark.getAttribute('data-'+key));
      mark.style.left = (50 + lo * 5000 / span)+'%';
      mark.style.width = ((hi-lo) * 5000 / span)+'%';
    });
    document.querySelectorAll('.range').forEach(cell => cell.textContent = cell.getAttribute('data-'+key));
    caption.textContent = notes[key];
  }
  selector.addEventListener('change', () => showBounds(selector.value));
  addEventListener('beforeprint', () => showBounds('ci'));
  addEventListener('afterprint', () => showBounds(selector.value));
  const options = document.querySelector('#family-cell');
  if (!options) return;
  const rows = {{ families|tojson }};
  const tbody = document.querySelector('#family-rows');
  const captionFamily = document.querySelector('#family-info');
  const percent = v => (v*100).toFixed(2)+'%';
  function drawFamilies() {
    const active = rows.filter(r => [r.model,r.env,r.population].join('/') === options.value);
    const total = active.reduce((n,r) => n+r.n,0);
    captionFamily.textContent = '共 '+active.length+' 类、'+total+' 题。各列为完整成功率，末列以百分点表示。部分类型题数较少，单类差值容易波动。';
    const fragment = document.createDocumentFragment();
    for (const r of active) {
      const line = document.createElement('tr');
      const d = Math.abs(r.delta)<.00005?'0.00':(r.delta<0?'−':'+')+Math.abs(r.delta*100).toFixed(2);
      const values = [r.family.replaceAll('_',' '),r.n,percent(r.base),percent(r.baseline),percent(r.self),percent(r.reference),d];
      values.forEach((v,i) => {
        const cell = document.createElement(i===0?'th':'td');
        if (i===0) cell.scope = 'row';
        if (i===6) cell.className = d==='0.00'?'neutral':(r.delta>0?'positive':'negative');
        cell.textContent = v;
        line.append(cell);
      });
      fragment.append(line);
    }
    tbody.replaceChildren(fragment);
  }
  options.addEventListener('change',drawFamilies);
  drawFamilies();
})();
