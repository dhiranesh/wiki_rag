import React from 'react';

/**
 * Lightweight, safe Markdown renderer (no dangerouslySetInnerHTML).
 * Supports headings, fenced code blocks, tables, bullet/ordered lists,
 * inline code, bold, italic, and HTTP(S) links.
 */

function renderInline(text, keyPrefix) {
  if (!text) return null;
  const pattern =
    /(`[^`]+`|\*\*[^*]+\*\*|__[^_]+__|\[[^\]]+\]\(https?:\/\/[^)\s]+\)|\*[^*\s][^*]*\*)/g;
  const parts = [];
  let lastIndex = 0;
  let match;
  let i = 0;

  while ((match = pattern.exec(text)) !== null) {
    if (match.index > lastIndex) {
      parts.push(text.slice(lastIndex, match.index));
    }
    const token = match[0];
    const key = `${keyPrefix}-${i++}`;

    if (token.startsWith('`')) {
      parts.push(<code key={key}>{token.slice(1, -1)}</code>);
    } else if (token.startsWith('**') || token.startsWith('__')) {
      parts.push(<strong key={key}>{token.slice(2, -2)}</strong>);
    } else if (token.startsWith('*')) {
      parts.push(<em key={key}>{token.slice(1, -1)}</em>);
    } else if (token.startsWith('[')) {
      const m = token.match(/^\[([^\]]+)\]\((https?:\/\/[^)\s]+)\)$/);
      if (m) {
        parts.push(
          <a key={key} href={m[2]} target="_blank" rel="noreferrer">
            {m[1]}
          </a>
        );
      } else {
        parts.push(token);
      }
    }

    lastIndex = match.index + token.length;
  }

  if (lastIndex < text.length) {
    parts.push(text.slice(lastIndex));
  }

  return parts;
}

function isTableSeparator(line) {
  return /^\s*\|?(\s*:?-{3,}:?\s*\|)+\s*:?-{3,}:?\s*\|?\s*$/.test(line);
}

function splitTableRow(line) {
  return line
    .trim()
    .replace(/^\|/, '')
    .replace(/\|$/, '')
    .split('|')
    .map((cell) => cell.trim());
}

export default function MarkdownText({ content }) {
  if (!content) return null;

  const lines = String(content).replace(/\r\n/g, '\n').split('\n');
  const blocks = [];
  let idx = 0;
  let blockKey = 0;

  while (idx < lines.length) {
    const line = lines[idx];

    // Fenced code block
    if (line.trim().startsWith('```')) {
      const lang = line.trim().slice(3).trim();
      const codeLines = [];
      idx++;
      while (idx < lines.length && !lines[idx].trim().startsWith('```')) {
        codeLines.push(lines[idx]);
        idx++;
      }
      idx++; // skip closing fence
      blocks.push(
        <pre key={`b-${blockKey++}`}>
          <code data-lang={lang || undefined}>{codeLines.join('\n')}</code>
        </pre>
      );
      continue;
    }

    // Blank line
    if (!line.trim()) {
      idx++;
      continue;
    }

    // Heading
    const headingMatch = line.match(/^(#{1,4})\s+(.+)$/);
    if (headingMatch) {
      const level = headingMatch[1].length;
      const text = headingMatch[2];
      const Tag = level <= 2 ? 'h3' : 'h4';
      blocks.push(
        <Tag key={`b-${blockKey++}`}>{renderInline(text, `h-${blockKey}`)}</Tag>
      );
      idx++;
      continue;
    }

    // Markdown table
    if (
      line.includes('|') &&
      idx + 1 < lines.length &&
      isTableSeparator(lines[idx + 1])
    ) {
      const headers = splitTableRow(line);
      idx += 2;
      const rows = [];
      while (idx < lines.length && lines[idx].trim() && lines[idx].includes('|')) {
        rows.push(splitTableRow(lines[idx]));
        idx++;
      }
      blocks.push(
        <table key={`b-${blockKey++}`}>
          <thead>
            <tr>
              {headers.map((h, ci) => (
                <th key={ci}>{renderInline(h, `th-${blockKey}-${ci}`)}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {rows.map((row, ri) => (
              <tr key={ri}>
                {headers.map((_, ci) => (
                  <td key={ci}>{renderInline(row[ci] || '', `td-${blockKey}-${ri}-${ci}`)}</td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      );
      continue;
    }

    // Unordered list
    if (/^\s*[-*•]\s+/.test(line)) {
      const items = [];
      while (idx < lines.length && /^\s*[-*•]\s+/.test(lines[idx])) {
        items.push(lines[idx].replace(/^\s*[-*•]\s+/, ''));
        idx++;
      }
      blocks.push(
        <ul key={`b-${blockKey++}`}>
          {items.map((item, ii) => (
            <li key={ii}>{renderInline(item, `ul-${blockKey}-${ii}`)}</li>
          ))}
        </ul>
      );
      continue;
    }

    // Ordered list
    if (/^\s*\d+\.\s+/.test(line)) {
      const items = [];
      while (idx < lines.length && /^\s*\d+\.\s+/.test(lines[idx])) {
        items.push(lines[idx].replace(/^\s*\d+\.\s+/, ''));
        idx++;
      }
      blocks.push(
        <ol key={`b-${blockKey++}`}>
          {items.map((item, ii) => (
            <li key={ii}>{renderInline(item, `ol-${blockKey}-${ii}`)}</li>
          ))}
        </ol>
      );
      continue;
    }

    // Paragraph (gather contiguous normal lines)
    const paraLines = [];
    while (
      idx < lines.length &&
      lines[idx].trim() &&
      !lines[idx].trim().startsWith('```') &&
      !/^(#{1,4})\s+/.test(lines[idx]) &&
      !/^\s*[-*•]\s+/.test(lines[idx]) &&
      !/^\s*\d+\.\s+/.test(lines[idx])
    ) {
      if (
        lines[idx].includes('|') &&
        idx + 1 < lines.length &&
        isTableSeparator(lines[idx + 1])
      ) {
        break;
      }
      paraLines.push(lines[idx]);
      idx++;
    }

    blocks.push(
      <p key={`b-${blockKey++}`}>
        {paraLines.map((pLine, pi) => (
          <React.Fragment key={pi}>
            {pi > 0 && <br />}
            {renderInline(pLine, `p-${blockKey}-${pi}`)}
          </React.Fragment>
        ))}
      </p>
    );
  }

  return <div className="markdown-body">{blocks}</div>;
}
