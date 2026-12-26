"""生成仅含盲审编号的离线逐样本审核页。"""

import hashlib
import json
from pathlib import Path


def write_review_html(output_dir: Path, blind_ids: list[str], *, rf_channel: int = 0) -> None:
    """不同审核包、通道和样本顺序的标注进度相互隔离。"""
    ids = json.dumps(blind_ids, ensure_ascii=True).replace("<", r"\u003c")
    key = hashlib.sha256(f"{output_dir.resolve()}\n{rf_channel}\n{ids}".encode()).hexdigest()
    html = _PAGE.replace("__KEY__", key).replace("__IDS__", ids)
    (output_dir / "review.html").write_text(html, encoding="utf-8")


_PAGE = r"""<!doctype html>
<html lang="zh-CN">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>逐样本盲审</title>
<style>
*{box-sizing:border-box}
body{margin:0 auto;padding:20px;max-width:1240px;font:16px/1.6 system-ui;color:#173241;background:#f4f7f8}
header,nav,.row{display:flex;align-items:center;gap:10px;flex-wrap:wrap}
header{justify-content:space-between;margin-bottom:16px}
h1{font-size:21px;margin:0}
main{display:grid;grid-template-columns:minmax(0,1fr) 340px;gap:20px}
section,aside{background:white;border:1px solid #dae3e6;border-radius:12px;padding:16px}
img{display:block;width:100%;object-fit:contain;max-height:75vh}
button,input,textarea{font:inherit;padding:6px 10px;border:1px solid #b6c9d1;background:white;border-radius:6px;color:inherit}
button{cursor:pointer}
button:disabled{opacity:.45;cursor:default}
button:hover,button:focus-visible{border-color:#006c65}
button[aria-pressed=true],#export{color:white;background:#006c65}
#choices{display:grid;gap:6px;margin:12px 0}
#choices button{text-align:left}
textarea,progress{width:100%;accent-color:#006c65}
small{display:block;color:#526d7b}
#warning{color:#a52d17}
@media(max-width:820px){main{grid-template-columns:1fr}}
</style>
<header>
<h1>逐样本盲审</h1>
<div class="row">
<button id="import">导入 CSV</button><input hidden type="file" id="file" accept=".csv">
<button id="export">导出 candidate_review.csv</button>
</div>
</header>
<main>
<section>
<nav><button id="prev">← 上一张</button><button id="next">下一张 →</button>
<button id="pending">下一个未审</button><strong id="position"></strong></nav>
<img id="image" alt="无法读取 STFT 图，请检查 images 目录">
<small>横轴为频率（从左到右），纵轴为时间（从下到上）。</small>
</section>
<aside>
<strong id="current"></strong>
<div id="counts"></div>
<progress id="progress" value="0"></progress>
<div id="choices"></div>
<label><small>备注（可选）</small><textarea id="notes" rows="2"></textarea></label>
<small>可辨认的弱图传也选 video。按 1/2/3 标注并前进，0 清除标注，左右键翻页，回车跳至未审。</small>
<div id="warning" role="alert"></div>
</aside>
</main>
<script>
"use strict";
const ids = __IDS__;
const key = "review-__KEY__";
const el = id => document.getElementById(id);
const codes = ["", "video", "other", "uncertain"];
const names = ["清除标注", "video（可辨认图传，保留）", "other（非图传，剔除）", "uncertain（无法判断，隔离）"];
let index = 0;
let rows = ids.map(id => [id, "", ""]);

function persist() {
  try { localStorage.setItem(key, JSON.stringify(rows)); }
  catch { el("warning").textContent = "缓存不可用，请及时导出 CSV。"; }
}

function show(i) {
  index = Math.max(0, Math.min(i, ids.length-1));
  el("prev").disabled = index === 0;
  el("next").disabled = index === ids.length - 1;
  el("current").textContent = ids[index];
  el("position").textContent = `当前第 ${index+1} 张，共 ${ids.length} 张`;
  el("image").src = "images/" + encodeURIComponent(ids[index]) + ".png";
  el("notes").value = rows[index][2];
  const done = rows.filter(row => row[1]).length;
  el("counts").textContent = (done === ids.length ? "已完成，请导出 " : "已审 ") + done + " / " + ids.length;
  el("progress").value = done / ids.length;
  el("pending").disabled = done === ids.length;
  for (const button of el("choices").children)
    button.setAttribute("aria-pressed", String(button.dataset.code === rows[index][1]));
}

function mark(n) {
  rows[index][1] = codes[n];
  persist();
  show(n ? index+1 : index);
}

for (const n of [1,2,3,0]) {
  const button = document.createElement("button");
  button.dataset.code = codes[n];
  button.textContent = n + "　" + names[n];
  button.onclick = () => mark(n);
  el("choices").append(button);
}
el("notes").oninput = () => { rows[index][2] = el("notes").value; persist(); };
el("prev").onclick = () => show(index-1);
el("next").onclick = () => show(index+1);
el("pending").onclick = () => {
  const next = rows.findIndex((row,i) => i > index && !row[1]);
  show(next >= 0 ? next : rows.findIndex(row => !row[1]));
};
document.onkeydown = e => {
  if (!ids.length || e.repeat || e.altKey || e.metaKey || e.ctrlKey || document.activeElement === el("notes")) return;
  if (/^[0-3]$/.test(e.key)) mark(+e.key);
  else if (e.key === "ArrowRight") show(index+1);
  else if (e.key === "ArrowLeft") show(index-1);
  else if (e.key === "Enter") { e.preventDefault(); el("pending").click(); }
};

function quote(value) {
  return /[",\r\n]/.test(value) ? '"' + value.replace(/"/g,'""') + '"' : value;
}
el("export").onclick = () => {
  const lines = ["blind_id,manual_label,notes", ...rows.map(row => row.map(quote).join(","))];
  const link = document.createElement("a");
  link.href = URL.createObjectURL(new Blob([lines.join("\r\n")], {type:"text/csv;charset=utf-8"}));
  link.download = "candidate_review.csv";
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 1000);
};

// 按字段解析，保留引号内的换行、逗号和双引号。
function parseCSV(text) {
  text = text.replace(/^\uFEFF/,"");
  const field = /(?:"((?:[^"]|"")*)"|([^",\r\n]*))(,|\r\n|\r|\n|$)/y;
  const data = [];
  let line = [];
  while (field.lastIndex < text.length) {
    const match = field.exec(text);
    if (!match) throw Error("CSV 引号格式有误");
    line.push(match[1] === undefined ? match[2] : match[1].replace(/""/g,'"'));
    if (match[3] === ",") {
      if (field.lastIndex === text.length) line.push("");
      else continue;
    }
    if (line.length > 1 || line[0]) data.push(line);
    line = [];
  }
  const header = data.shift() || [];
  const bi = header.indexOf("blind_id"), li = header.indexOf("manual_label"), ni = header.indexOf("notes");
  if (bi < 0 || li < 0 || new Set(header).size !== header.length) throw Error("CSV 列名缺失或重复");
  const allowed = new Set(ids), imported = new Map();
  for (const row of data) {
    const id = row[bi], label = row[li];
    if (!allowed.has(id) || imported.has(id)) throw Error("未知或重复的盲审编号 " + id);
    if (row.length !== header.length || !codes.includes(label)) throw Error(id + " 标注格式错误");
    imported.set(id, [id, label, ni < 0 ? "" : row[ni]]);
  }
  if (!imported.size) throw Error("没有可导入的记录");
  return imported;
}

el("import").onclick = () => el("file").click();
el("file").onchange = async event => {
  const file = event.target.files[0];
  if (!file) return;
  event.target.value = "";
  try {
    const imported = parseCSV(await file.text());
    if (!confirm("将覆盖 CSV 中 " + imported.size + " 个编号的标注，其他标注保留。继续导入吗？")) return;
    rows = rows.map(row => imported.get(row[0]) ?? row);
    el("warning").textContent = "";
    persist();
    show(rows.findIndex(row => !row[1]));
  } catch (error) { el("warning").textContent = "导入失败，原标注已保留。" + error.message; }
};

try {
  const saved = JSON.parse(localStorage.getItem(key));
  if (Array.isArray(saved) && saved.length === ids.length && saved.every((row,i) =>
      row[0] === ids[i] && codes.includes(row[1]) && typeof row[2] === "string")) rows = saved;
} catch { el("warning").textContent = "缓存不可用，请及时导出 CSV。"; }
if (ids.length) show(rows.findIndex(row => !row[1]));
else document.body.textContent = "暂无待审样本。";
</script>
</html>
"""
