"""生成不含来源信息的离线信号盲审页。"""

import hashlib
import json
from pathlib import Path


def write_review_html(output_dir: Path, blind_ids: list[str], *, holdout: bool = False) -> None:
    """只嵌入盲审编号，图片与页面一起分发。"""
    ids = json.dumps(blind_ids, ensure_ascii=True).replace("<", r"\u003c")
    key = hashlib.sha256(ids.encode()).hexdigest()
    html = _PAGE.replace("__KEY__", key).replace("__IDS__", ids)
    if holdout:
        html = html.replace("CH0 信号盲审", "CH0 E5 独立盲审").replace("signal_review.csv", "signal_e5.csv")
        html = html.replace("图传频率范围可选，按 bin 填写，0 最低，511 最高。",
                            "P2 请尽量填写图传频段（0–511，含两端）。N1 有 Wi-Fi 时请勾选。无法判断频段可留空。")
    (output_dir / "review.html").write_text(html, encoding="utf-8")


_PAGE = r"""<!doctype html>
<html lang="zh-CN">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>CH0 信号盲审</title>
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
input{width:82px}
input[type=checkbox]{width:auto;accent-color:#006c65}
#attributes{display:grid;grid-template-columns:1fr 1fr;margin:8px 0}
textarea,progress{width:100%;accent-color:#006c65}
small{display:block;color:#526d7b}
#warning{color:#a52d17}
@media(max-width:820px){main{grid-template-columns:1fr}}
</style>
<header>
<h1>CH0 信号盲审</h1>
<div class="row">
<button id="import">导入 CSV</button><input hidden type="file" id="file" accept=".csv">
<button id="export">导出 CSV</button>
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
<small>图传伴随跳频、无明显 Wi-Fi 时选 P1 并勾选跳频。无法确认是否有图传选 5。</small>
<fieldset id="attributes">
<legend>信号属性（可多选）</legend>
<label><input id="weak" type="checkbox">弱图传</label>
<label><input id="wifi" type="checkbox">疑似 Wi-Fi</label>
<label><input id="hopping" type="checkbox">疑似跳频</label>
<label><input id="burst" type="checkbox">突发</label>
</fieldset>
<div class="row">
<label>低频 <input id="low" inputmode="numeric" placeholder="0"></label>
<label>高频 <input id="high" inputmode="numeric" placeholder="511"></label>
</div>
<small>图传频率范围可选，按 bin 填写，0 最低，511 最高。</small>
<label>备注<textarea id="notes" rows="2"></textarea></label>
<small>数字键分类，方向键翻页，回车跳到未审样本。请定期导出 CSV 备份，换浏览器或移动目录后需重新导入。</small>
<div id="warning" role="alert"></div>
</aside>
</main>
<script>
"use strict";
const ids = __IDS__;
const legacyKey = "signal-review-__KEY__";
const cacheKey = legacyKey + "-attributes-v1";
const attributes = ["weak","wifi","hopping","burst"];
const legacyColumns = ["blind_id","signal_class","video_bin_low","video_bin_high","notes"];
const columns = ["blind_id","signal_class",...attributes,"video_bin_low","video_bin_high","notes"];
const labels = [
  ["","未审"],["P1","有图传，无明显 Wi-Fi"],["P2","图传与明显 Wi-Fi 共存"],
  ["N1","有其他信号，无图传"],["N2","纯背景或噪声（评价归 N1）"],["U","无法确认是否有图传"]
];
const el = id => document.getElementById(id);
let index = 0;
let rows = ids.map(id => [id,"","0","0","0","0","","",""]);

// 旧标签 P2、N2 与新版含义不同，必须按旧表头或缓存键迁移。
function migrate([id,old,...details]) {
  const classes = {"":"",P1:"P1",P2:"P1",P3:"P2",N1:"N1",N2:"N1",N3:"N2",N4:"N1",N5:"N1",uncertain:"U"};
  if (!Object.prototype.hasOwnProperty.call(classes,old) || details.length !== 3)
    throw Error(id + " 旧版标注无效");
  const flags = [old==="P2",["P3","N1","N5"].includes(old),["N4","N5"].includes(old),old==="N2"];
  return [id,classes[old],...flags.map(v => v ? "1" : "0"),...details];
}

// null 表示可自由勾选，其余按主标签锁定。
function fixedFlags(code) {
  if (!code || code==="N2") return ["0","0","0","0"];
  if (code.startsWith("P")) return [null,code==="P2" ? "1" : "0",null,null];
  return ["0",null,null,null];
}

function validRange([,code,,,,,lo,hi]) {
  if (!lo && !hi) return true;
  return code.startsWith("P") && /^\d+$/.test(lo) && /^\d+$/.test(hi)
    && Number(lo) <= Number(hi) && Number(hi) <= 511;
}

function update() {
  const done = rows.filter(row => row[1] && validRange(row)).length;
  const unsure = rows.filter(row => row[1] === "U").length;
  el("counts").textContent = `已审 ${done} / ${ids.length}　无法确认 ${unsure}`
    + (done === ids.length ? "　已全部审核，请导出 CSV。" : "");
  el("progress").max = ids.length;
  el("progress").value = done;
  el("warning").textContent = validRange(rows[index]) ? "" : "请填完整的 0–511 整数区间，或同时留空。";
  try {
    localStorage.setItem(cacheKey, JSON.stringify({index,rows}));
  } catch {
    el("warning").textContent += " 本地缓存不可用，请导出 CSV 保存。";
  }
}

function show(i) {
  if (i < 0 || i >= rows.length) return;
  index = i;
  el("prev").disabled = index === 0;
  el("next").disabled = index === rows.length - 1;
  const [id,code,,,,,lo,hi,notes] = rows[index];
  fixedFlags(code).forEach((fixed,n) => {
    el(attributes[n]).checked = rows[index][n+2] === "1";
    el(attributes[n]).disabled = fixed !== null;
  });
  el("position").textContent = `当前第 ${index+1} 张，共 ${ids.length} 张`;
  el("current").textContent = id;
  el("image").src = "images/" + encodeURIComponent(id) + ".png";
  el("low").value = lo;
  el("high").value = hi;
  el("low").disabled = el("high").disabled = !code.startsWith("P");
  el("notes").value = notes;
  labels.forEach(([value],n) => el("choices").children[n].setAttribute("aria-pressed",value===code));
  update();
}

function choose(n) {
  const row = rows[index], code = labels[n][0];
  if (!code.startsWith("P") && (row[6] || row[7])) {
    if (!confirm("更改分类会清空图传频率范围，继续吗？")) return;
    row[6] = row[7] = "";
  }
  row[1] = code;
  fixedFlags(code).forEach((fixed,n) => { if (fixed !== null) row[n+2] = fixed; });
  show(index);
}

function pending() {
  for (let step=1; step<=rows.length; step++) {
    const i = (index + step) % rows.length;
    if (!rows[i][1] || !validRange(rows[i])) return show(i);
  }
  alert("已全部审核，请导出 CSV。");
}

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
  const header = data.shift();
  const legacy = JSON.stringify(header) === JSON.stringify(legacyColumns);
  if (!legacy && JSON.stringify(header) !== JSON.stringify(columns)) throw Error("CSV 列名或顺序不符");
  const byId = new Map(data.map(row => [row[0],legacy ? migrate(row) : row]));
  if (!data.length || byId.size !== data.length) throw Error("盲审编号为空或重复");
  const allowed = new Set(ids);
  for (const id of byId.keys()) {
    if (!allowed.has(id)) throw Error("存在未知盲审编号 " + id);
    const row = byId.get(id);
    if (row.length !== columns.length || !labels.some(([code]) => code===row[1]) || !validRange(row))
      throw Error(id + " 标注格式错误");
    fixedFlags(row[1]).forEach((fixed,n) => {
      if (row[n+2]==="") row[n+2] = fixed ?? "0";
      if (!["0","1"].includes(row[n+2]) || (fixed !== null && fixed !== row[n+2]))
        throw Error(id + " 属性与主标签不符 " + attributes[n]);
    });
  }
  return byId;
}

function csvText() {
  return "\uFEFF" + [columns,...rows].map(row =>
    row.map(value => '"' + value.replace(/"/g,'""') + '"').join(",")
  ).join("\r\n") + "\r\n";
}

el("export").onclick = () => {
  const bad = rows.findIndex(row => !validRange(row));
  if (bad >= 0) return show(bad);
  const link = document.createElement("a");
  link.href = URL.createObjectURL(new Blob([csvText()],{type:"text/csv;charset=utf-8"}));
  link.download = "signal_review.csv";
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href),1000);
};
el("import").onclick = () => el("file").click();
el("file").onchange = async event => {
  const file = event.target.files[0];
  if (!file) return;
  event.target.value = "";
  try {
    const imported = parseCSV(await file.text());
    if (!confirm(`将覆盖 CSV 中 ${imported.size} 个编号的标注（包括未审），其他标注保留。继续导入吗？`)) return;
    rows = rows.map(row => imported.get(row[0]) ?? row);
    show(Math.max(0,rows.findIndex(row => !row[1])));
  } catch (error) { alert("导入失败，原标注已保留。" + error.message); }
};

labels.forEach(([code,name],n) => {
  const button = document.createElement("button");
  button.textContent = `${n}　${code} ${name}`;
  button.onclick = () => choose(n);
  el("choices").append(button);
});
attributes.forEach((id,n) => {
  el(id).onchange = event => { rows[index][n+2] = event.target.checked ? "1" : "0"; update(); };
});
["low","high","notes"].forEach((id,n) => {
  el(id).oninput = event => { rows[index][n+6] = event.target.value; update(); };
});
el("prev").onclick = () => show(index-1);
el("next").onclick = () => show(index+1);
el("pending").onclick = pending;
document.addEventListener("keydown",event => {
  if (event.ctrlKey || event.metaKey || event.altKey || event.target.matches("input:not([type=checkbox]),textarea")) return;
  if (/^[0-5]$/.test(event.key)) choose(Number(event.key));
  else if (event.key==="ArrowLeft") show(index-1);
  else if (event.key==="ArrowRight") show(index+1);
  else if (event.key==="Enter" && !event.target.matches("button")) pending();
  else return;
  event.preventDefault();
});
try {
  const current = localStorage.getItem(cacheKey);
  const saved = JSON.parse(current ?? localStorage.getItem(legacyKey));
  if (saved) {
    rows = current ? saved.rows : saved.rows.map(migrate);
    index = saved.index;
  }
} catch { /* 浏览器可能禁用本地存储，update 会提示手动备份。 */ }
if (ids.length) show(index);
else document.body.textContent = "暂无待审样本。";
</script>
</html>
"""
