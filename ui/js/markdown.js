// Safe Markdown renderer: unclosed streaming fences, Markdown tables, sandboxed SVG/flowchart study diagrams, safe links only, blocks untrusted inline SVG image URLs.

import { escapeHtml } from "./core.js";

const SAFE_SVG_TAGS = new Set([
  "svg", "g", "defs", "symbol", "use", "marker", "clippath", "mask", "pattern",
  "lineargradient", "radialgradient", "stop", "path", "rect", "circle", "ellipse",
  "line", "polyline", "polygon", "text", "tspan", "title", "desc", "style",
]);

function isBlockedSvgUrl(rawUrl) {
  const low = String(rawUrl || "").toLowerCase().trim();
  if (low.startsWith("data:image/svg")) return true;
  const basePath = low.split(/[?#]/)[0];
  return basePath.endsWith(".svg") || basePath.endsWith(".svgz");
}

function utf8ToBase64(str) {
  const bytes = new TextEncoder().encode(str);
  let bin = "";
  for (let i = 0; i < bytes.length; i++) {
    bin += String.fromCharCode(bytes[i]);
  }
  return btoa(bin);
}

export function sanitizeSvgDiagram(rawSource) {
  if (typeof DOMParser === "undefined" || typeof XMLSerializer === "undefined") {
    return null;
  }
  const src = String(rawSource || "").trim();
  const startIdx = src.search(/<svg[\s>]/i);
  const endMatch = src.match(/<\/svg\s*>/i);
  if (startIdx < 0 || !endMatch) return null;
  const endIdx = (endMatch.index || 0) + endMatch[0].length;
  if (endIdx <= startIdx) return null;

  // Escape bare ampersands that LLMs often write inside <text> labels (e.g. "Read & Write")
  const xmlSlice = src
    .slice(startIdx, endIdx)
    .replace(/&(?!(?:amp|lt|gt|quot|apos|#\d+|#x[0-9a-fA-F]+);)/g, "&amp;");

  let doc;
  try {
    doc = new DOMParser().parseFromString(xmlSlice, "image/svg+xml");
  } catch {
    return null;
  }
  if (!doc || !doc.documentElement || doc.querySelector("parsererror")) {
    return null;
  }
  const root = doc.documentElement;
  if ((root.localName || root.tagName || "").toLowerCase() !== "svg") {
    return null;
  }

  // Walk snapshot of all elements and enforce strict tag + attribute allowlist
  const allEls = Array.from(root.querySelectorAll("*"));
  for (const el of allEls) {
    const tag = (el.localName || el.tagName || "").toLowerCase();
    if (!SAFE_SVG_TAGS.has(tag)) {
      el.remove();
      continue;
    }
    if (tag === "style") {
      const css = (el.textContent || "")
        .replace(/@import[^;]+;?/gi, "")
        .replace(/url\s*\(\s*['"]?(?!#)[^)]+\)/gi, "none")
        .replace(/javascript\s*:/gi, "");
      el.textContent = css;
    }
    for (const attr of Array.from(el.attributes)) {
      const aName = attr.name.toLowerCase();
      const aVal = (attr.value || "").trim();
      if (aName.startsWith("on")) {
        el.removeAttribute(attr.name);
        continue;
      }
      if (aName === "href" || aName === "xlink:href") {
        if (!aVal.startsWith("#")) {
          el.removeAttribute(attr.name);
        }
        continue;
      }
      if (aName === "style") {
        const cleanStyle = aVal
          .replace(/url\s*\(\s*['"]?(?!#)[^)]+\)/gi, "none")
          .replace(/javascript\s*:/gi, "")
          .replace(/expression\s*\(/gi, "");
        el.setAttribute("style", cleanStyle);
        continue;
      }
      if (/^(?:javascript|data|vbscript)\s*:/i.test(aVal)) {
        el.removeAttribute(attr.name);
      }
    }
  }

  // Clean root attributes too
  for (const attr of Array.from(root.attributes)) {
    const aName = attr.name.toLowerCase();
    const aVal = (attr.value || "").trim();
    if (aName.startsWith("on") || /^(?:javascript|data|vbscript)\s*:/i.test(aVal)) {
      root.removeAttribute(attr.name);
    }
  }
  root.setAttribute("xmlns", "http://www.w3.org/2000/svg");
  if (!root.getAttribute("viewBox") && !root.getAttribute("width")) {
    root.setAttribute("viewBox", "0 0 780 480");
  }

  const cleanXml = new XMLSerializer().serializeToString(root);
  const dataUrl = `data:image/svg+xml;base64,${utf8ToBase64(cleanXml)}`;
  return { cleanXml, dataUrl };
}

function mermaidFlowchartToSvg(code) {
  const lines = String(code || "")
    .split(/\r?\n/)
    .map((l) => l.trim())
    .filter((l) => l && !l.startsWith("%%"));
  if (lines.length < 2) return null;

  const head = lines[0].match(/^(?:flowchart|graph)\s+(TD|TB|LR|BT|RL)\b/i);
  if (!head) return null;
  const dir = head[1].toUpperCase();
  const isLR = dir === "LR" || dir === "RL";

  const nodes = new Map();
  const edges = [];

  function ensureNode(rawToken) {
    const tok = rawToken.trim();
    const m = tok.match(/^([A-Za-z0-9_.-]+)(?:\s*(\(\([^)]+\)\)|\[[^\]]+\]|\([^)]+\)|\{[^}]+\}))?$/);
    if (!m) return null;
    const id = m[1];
    let shape = "rect";
    let label = nodes.has(id) ? nodes.get(id).label : id;
    if (m[2]) {
      const rawBox = m[2];
      if (rawBox.startsWith("((")) {
        shape = "circle";
        label = rawBox.slice(2, -2);
      } else if (rawBox.startsWith("{")) {
        shape = "diamond";
        label = rawBox.slice(1, -1);
      } else if (rawBox.startsWith("(")) {
        shape = "round";
        label = rawBox.slice(1, -1);
      } else {
        shape = "rect";
        label = rawBox.slice(1, -1);
      }
      label = label.replace(/^["']|["']$/g, "").trim() || id;
    }
    if (!nodes.has(id)) {
      nodes.set(id, { id, label, shape });
    } else if (m[2]) {
      nodes.get(id).label = label;
      nodes.get(id).shape = shape;
    }
    return id;
  }

  for (let idx = 1; idx < lines.length; idx++) {
    const ln = lines[idx].replace(/;$/, "").trim();
    if (/^(?:subgraph|end|style|classDef|class|click)\b/i.test(ln)) continue;
    const edgeMatch = ln.match(/^(.+?)\s*(?:-->|==>|-\.->|---)\s*(?:\|([^|]*)\|\s*)?(.+)$/);
    if (edgeMatch) {
      const fromId = ensureNode(edgeMatch[1]);
      const edgeLabel = (edgeMatch[2] || "").trim();
      const toId = ensureNode(edgeMatch[3]);
      if (fromId && toId) {
        edges.push({ from: fromId, to: toId, label: edgeLabel });
      }
    } else {
      ensureNode(ln);
    }
  }

  if (nodes.size === 0) return null;

  // Assign topological layers for clean visual rank layout
  const indeg = new Map();
  const adj = new Map();
  for (const id of nodes.keys()) {
    indeg.set(id, 0);
    adj.set(id, []);
  }
  for (const e of edges) {
    adj.get(e.from).push(e.to);
    indeg.set(e.to, (indeg.get(e.to) || 0) + 1);
  }
  const rank = new Map();
  const queue = [];
  for (const [id, d] of indeg.entries()) {
    if (d === 0) {
      rank.set(id, 0);
      queue.push(id);
    }
  }
  if (queue.length === 0) {
    const firstId = nodes.keys().next().value;
    rank.set(firstId, 0);
    queue.push(firstId);
  }
  while (queue.length > 0) {
    const u = queue.shift();
    const r = rank.get(u) || 0;
    for (const v of adj.get(u) || []) {
      if (!rank.has(v)) {
        rank.set(v, r + 1);
        queue.push(v);
      }
    }
  }
  for (const id of nodes.keys()) {
    if (!rank.has(id)) rank.set(id, 0);
  }

  const layers = new Map();
  let maxRank = 0;
  let maxPerLayer = 1;
  for (const [id, r] of rank.entries()) {
    if (!layers.has(r)) layers.set(r, []);
    layers.get(r).push(id);
    if (r > maxRank) maxRank = r;
    if (layers.get(r).length > maxPerLayer) maxPerLayer = layers.get(r).length;
  }

  const boxW = 168;
  const boxH = 52;
  const gapMain = isLR ? 230 : 108;
  const gapCross = isLR ? 92 : 204;
  const pad = 44;
  const svgW = isLR ? pad * 2 + maxRank * gapMain + boxW : Math.max(520, pad * 2 + (maxPerLayer - 1) * gapCross + boxW);
  const svgH = isLR ? Math.max(260, pad * 2 + (maxPerLayer - 1) * gapCross + boxH) : pad * 2 + maxRank * gapMain + boxH;

  const coords = new Map();
  for (let r = 0; r <= maxRank; r++) {
    const row = layers.get(r) || [];
    for (let j = 0; j < row.length; j++) {
      let cx;
      let cy;
      if (isLR) {
        cx = pad + r * gapMain + boxW / 2;
        const span = (row.length - 1) * gapCross;
        cy = svgH / 2 - span / 2 + j * gapCross;
      } else {
        const span = (row.length - 1) * gapCross;
        cx = svgW / 2 - span / 2 + j * gapCross;
        cy = pad + r * gapMain + boxH / 2;
      }
      coords.set(row[j], { cx, cy });
    }
  }

  const xmlEsc = (t) => String(t).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");
  const parts = [
    `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${svgW} ${svgH}">`,
    `<defs><marker id="mArrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M 0 1 L 10 5 L 0 9 z" fill="#475569"/></marker></defs>`,
    `<rect width="${svgW}" height="${svgH}" rx="14" fill="#f8fafc" stroke="#cbd5e1"/>`,
  ];

  for (const e of edges) {
    const a = coords.get(e.from);
    const b = coords.get(e.to);
    if (!a || !b) continue;
    let x1 = a.cx;
    let y1 = a.cy;
    let x2 = b.cx;
    let y2 = b.cy;
    if (isLR) {
      x1 += a.cx <= b.cx ? boxW / 2 : -boxW / 2;
      x2 += a.cx <= b.cx ? -boxW / 2 - 4 : boxW / 2 + 4;
    } else {
      y1 += a.cy <= b.cy ? boxH / 2 : -boxH / 2;
      y2 += a.cy <= b.cy ? -boxH / 2 - 4 : boxH / 2 + 4;
    }
    parts.push(`<line x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}" stroke="#475569" stroke-width="2" marker-end="url(#mArrow)"/>`);
    if (e.label) {
      const mx = (x1 + x2) / 2;
      const my = (y1 + y2) / 2 - 6;
      parts.push(`<text x="${mx}" y="${my}" text-anchor="middle" fill="#334155" font-family="Segoe UI, Arial, sans-serif" font-size="11.5" font-weight="600">${xmlEsc(e.label)}</text>`);
    }
  }

  for (const [id, n] of nodes.entries()) {
    const c = coords.get(id);
    if (!c) continue;
    const x = c.cx - boxW / 2;
    const y = c.cy - boxH / 2;
    const rx = n.shape === "circle" ? 26 : n.shape === "round" ? 16 : 9;
    const fill = n.shape === "diamond" ? "#fef3c7" : "#e0f2fe";
    const stroke = n.shape === "diamond" ? "#d97706" : "#0284c7";
    parts.push(`<rect x="${x}" y="${y}" width="${boxW}" height="${boxH}" rx="${rx}" fill="${fill}" stroke="${stroke}" stroke-width="1.8"/>`);
    const shortLabel = n.label.length > 24 ? `${n.label.slice(0, 22)}…` : n.label;
    parts.push(`<text x="${c.cx}" y="${c.cy + 5}" text-anchor="middle" fill="#0f172a" font-family="Segoe UI, Arial, sans-serif" font-size="13" font-weight="600">${xmlEsc(shortLabel)}</text>`);
  }

  parts.push("</svg>");
  return sanitizeSvgDiagram(parts.join(""));
}

function renderDiagramCard(sanitized, rawCode, label = "Diagram (SVG)") {
  const escapedCode = escapeHtml(rawCode);
  return `
    <div class="code-block diagram-card">
      <div class="code-header">
        <span>${escapeHtml(label)}</span>
        <div class="diagram-actions">
          <button class="copy-btn toggle-svg-code-btn" type="button">Code</button>
          <button class="copy-btn dl-svg-btn" type="button">Download SVG</button>
          <button class="copy-btn" type="button">Copy</button>
        </div>
      </div>
      <div class="diagram-preview-wrap">
        <img class="md-diagram-img" src="${sanitized.dataUrl}" data-diagram-zoom="1" alt="${escapeHtml(label)}" title="Click to zoom full-screen" />
      </div>
      <pre class="diagram-source-pre"><code>${escapedCode}</code></pre>
    </div>
  `;
}

export function formatInline(escaped) {
  // Inline code first using placeholders so bold/italic/links won't touch inside backticks
  const codes = [];
  let s = escaped.replace(/`([^`\n]+)`/g, (_, code) => {
    const idx = codes.length;
    codes.push(`<code class="inline-code">${code}</code>`);
    return `\x00IC${idx}\x00`;
  });

  // Safe markdown images: block SVG refs; allow local /api/attachments/ images lazily
  const imgs = [];
  s = s.replace(/!\[([^\]]*)\]\(([^)\s]+)\)/g, (_, alt, url) => {
    const decoded = url.replace(/&amp;/g, "&");
    const idx = imgs.length;
    if (isBlockedSvgUrl(decoded)) {
      const label = alt ? `: ${alt}` : "";
      imgs.push(`<span class="md-blocked-img">[SVG image blocked${label}]</span>`);
      return `\x00IM${idx}\x00`;
    }
    if (decoded.startsWith("/api/attachments/")) {
      const cleanPath = decoded.split(/[?#]/)[0];
      if (/\.(?:webm|mp4)$/i.test(cleanPath)) {
        imgs.push(`<video class="md-inline-video" src="${url}" controls autoplay loop muted playsinline></video>`);
      } else {
        imgs.push(`<img class="md-inline-img" src="${url}" alt="${alt}" loading="lazy" data-lightbox-src="${url}" />`);
      }
      return `\x00IM${idx}\x00`;
    }
    if (/^https?:\/\//i.test(decoded)) {
      imgs.push(`<a href="${url}" target="_blank" rel="noopener noreferrer">${alt || url}</a>`);
      return `\x00IM${idx}\x00`;
    }
    imgs.push(alt || "");
    return `\x00IM${idx}\x00`;
  });

  s = s.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
  s = s.replace(/__([^_]+)__/g, "<strong>$1</strong>");
  s = s.replace(/(^|[^*])\*([^*\n]+)\*(?!\*)/g, "$1<em>$2</em>");

  // Safe markdown links: allow http:, https:, mailto:, and local /api/attachments/ download links
  s = s.replace(/\[([^\]]+)\]\(([^)\s]+)\)/g, (_, label, url) => {
    const decoded = url.replace(/&amp;/g, "&");
    if (decoded.startsWith("/api/attachments/") && !isBlockedSvgUrl(decoded)) {
      return `<a href="${url}" download style="color:var(--accent-2); text-decoration:underline; font-weight:600;">${label}</a>`;
    }
    if (/^(https?:\/\/|mailto:)/i.test(decoded)) {
      return `<a href="${url}" target="_blank" rel="noopener noreferrer">${label}</a>`;
    }
    return label;
  });

  s = s.replace(/\x00IM(\d+)\x00/g, (_, i) => imgs[Number(i)]);
  s = s.replace(/\x00IC(\d+)\x00/g, (_, i) => codes[Number(i)]);
  return s;
}

function isTableSeparatorLine(line) {
  return /^\s*\|?\s*:?-{2,}:?\s*(?:\|\s*:?-{2,}:?\s*)+\|?\s*$/.test(line);
}

function splitTableCells(line) {
  const trimmed = line.trim().replace(/^\|/, "").replace(/\|$/, "");
  return trimmed.split("|").map((c) => formatInline(c.trim()));
}

export function renderMarkdownBlocks(text) {
  const escaped = escapeHtml(text).replace(/\r\n/g, "\n");
  const lines = escaped.split("\n");
  const out = [];
  let i = 0;

  while (i < lines.length) {
    const line = lines[i];
    if (/^\s*$/.test(line)) {
      i++;
      continue;
    }
    if (/^\s*---+\s*$/.test(line)) {
      out.push("<hr />");
      i++;
      continue;
    }
    // Markdown tables: | Col 1 | Col 2 | followed by |---|---|
    if (line.includes("|") && i + 1 < lines.length && isTableSeparatorLine(lines[i + 1])) {
      const headers = splitTableCells(line);
      i += 2;
      const bodyRows = [];
      while (i < lines.length && lines[i].includes("|") && !/^\s*$/.test(lines[i])) {
        const cells = splitTableCells(lines[i]);
        bodyRows.push(`<tr>${headers.map((_, cIdx) => `<td>${cells[cIdx] ?? ""}</td>`).join("")}</tr>`);
        i++;
      }
      out.push(
        `<div class="md-table-wrap"><table class="md-table"><thead><tr>${headers.map((h) => `<th>${h}</th>`).join("")}</tr></thead><tbody>${bodyRows.join("")}</tbody></table></div>`,
      );
      continue;
    }
    const hMatch = line.match(/^(#{1,6})\s*(.*)$/);
    if (hMatch) {
      if (!hMatch[2].trim()) {
        i++;
        continue;
      }
      const lvl = Math.min(4, hMatch[1].length);
      out.push(`<h${lvl}>${formatInline(hMatch[2])}</h${lvl}>`);
      i++;
      continue;
    }
    if (/^&gt;\s?/.test(line)) {
      const bq = [];
      while (i < lines.length && /^&gt;\s?/.test(lines[i])) {
        bq.push(formatInline(lines[i].replace(/^&gt;\s?/, "")));
        i++;
      }
      out.push(`<blockquote>${bq.join("<br />")}</blockquote>`);
      continue;
    }
    if (/^\s*[-*]\s+/.test(line)) {
      const items = [];
      while (i < lines.length && /^\s*[-*]\s+/.test(lines[i])) {
        items.push(`<li>${formatInline(lines[i].replace(/^\s*[-*]\s+/, ""))}</li>`);
        i++;
      }
      out.push(`<ul>${items.join("")}</ul>`);
      continue;
    }
    if (/^\s*\d+\.\s+/.test(line)) {
      const items = [];
      while (i < lines.length && /^\s*\d+\.\s+/.test(lines[i])) {
        items.push(`<li>${formatInline(lines[i].replace(/^\s*\d+\.\s+/, ""))}</li>`);
        i++;
      }
      out.push(`<ol>${items.join("")}</ol>`);
      continue;
    }
    const para = [];
    while (
      i < lines.length &&
      !/^\s*$/.test(lines[i]) &&
      !/^(#{1,6})\s+/.test(lines[i]) &&
      !/^\s*---+\s*$/.test(lines[i]) &&
      !/^&gt;\s?/.test(lines[i]) &&
      !/^\s*[-*]\s+/.test(lines[i]) &&
      !/^\s*\d+\.\s+/.test(lines[i]) &&
      !(lines[i].includes("|") && i + 1 < lines.length && isTableSeparatorLine(lines[i + 1]))
    ) {
      para.push(formatInline(lines[i]));
      i++;
    }
    out.push(`<p>${para.join("<br />")}</p>`);
  }
  return out.join("");
}

export function renderMarkdown(rawText) {
  if (!rawText) return "";
  const fenceRe = /```([a-zA-Z0-9_+\-.]*)\n?([\s\S]*?)```/g;
  let html = "";
  let lastIdx = 0;
  let match;

  while ((match = fenceRe.exec(rawText)) !== null) {
    if (match.index > lastIdx) {
      html += renderMarkdownBlocks(rawText.slice(lastIdx, match.index));
    }
    const rawLang = (match[1] || "text").trim();
    const lowLang = rawLang.toLowerCase();
    const rawCode = match[2].replace(/\n$/, "");

    if (lowLang === "svg" || ((lowLang === "xml" || lowLang === "html") && /^\s*<svg[\s>]/i.test(rawCode))) {
      const sanitized = sanitizeSvgDiagram(rawCode);
      if (sanitized) {
        html += renderDiagramCard(sanitized, sanitized.cleanXml, "Study Diagram (SVG)");
        lastIdx = fenceRe.lastIndex;
        continue;
      }
    } else if (lowLang === "mermaid") {
      const flowSvg = mermaidFlowchartToSvg(rawCode);
      if (flowSvg) {
        html += renderDiagramCard(flowSvg, rawCode, "Flowchart Diagram");
        lastIdx = fenceRe.lastIndex;
        continue;
      }
    }

    const lang = escapeHtml(rawLang || "text");
    const code = escapeHtml(rawCode);
    html += `
      <div class="code-block">
        <div class="code-header">
          <span>${lang}</span>
          <button class="copy-btn" type="button">Copy</button>
        </div>
        <pre><code>${code}</code></pre>
      </div>
    `;
    lastIdx = fenceRe.lastIndex;
  }

  if (lastIdx < rawText.length) {
    const rest = rawText.slice(lastIdx);
    // Handle unclosed streaming fence gracefully
    const openFence = rest.match(/```([a-zA-Z0-9_+\-.]*)\n?([\s\S]*)$/);
    if (openFence) {
      const before = rest.slice(0, openFence.index);
      if (before) html += renderMarkdownBlocks(before);
      const rawLang = (openFence[1] || "text").trim();
      const lowLang = rawLang.toLowerCase();
      if (lowLang === "svg" || lowLang === "mermaid") {
        html += `
          <div class="code-block diagram-card streaming">
            <div class="code-header">
              <span>Drawing ${escapeHtml(rawLang.toUpperCase())} diagram…</span>
            </div>
            <div class="diagram-streaming-body">Sketching shapes, arrows &amp; study labels…</div>
          </div>
        `;
      } else {
        const lang = escapeHtml(rawLang || "text");
        const code = escapeHtml(openFence[2]);
        html += `
          <div class="code-block">
            <div class="code-header">
              <span>${lang}</span>
              <button class="copy-btn" type="button">Copy</button>
            </div>
            <pre><code>${code}</code></pre>
          </div>
        `;
      }
    } else {
      html += renderMarkdownBlocks(rest);
    }
  }
  return html;
}
