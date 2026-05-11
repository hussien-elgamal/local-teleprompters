import type { Script } from '@/hooks/use-scripts';

export async function readMarkdownFile(file: File): Promise<{ name: string; content: string }> {
  const raw = await file.text();
  const { title, body } = splitTitleAndBody(raw);
  const fallbackName = file.name.replace(/\.(md|markdown|txt)$/i, '').trim();
  return {
    name: title || fallbackName || 'Untitled script',
    content: body,
  };
}

function splitTitleAndBody(raw: string): { title: string | null; body: string } {
  const lines = raw.split(/\r?\n/);
  let firstNonEmpty = -1;
  for (let i = 0; i < lines.length; i++) {
    if (lines[i].trim().length > 0) {
      firstNonEmpty = i;
      break;
    }
  }
  if (firstNonEmpty === -1) {
    return { title: null, body: '' };
  }
  const match = lines[firstNonEmpty].match(/^#\s+(.+?)\s*$/);
  if (match) {
    const body = lines
      .slice(firstNonEmpty + 1)
      .join('\n')
      .replace(/^\s+/, '');
    return { title: match[1].trim(), body };
  }
  return { title: null, body: raw };
}

export function downloadScriptAsMarkdown(script: Script) {
  const markdown = `# ${script.name}\n\n${script.content.trim()}\n`;
  const blob = new Blob([markdown], { type: 'text/markdown;charset=utf-8' });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = `${slugify(script.name)}.md`;
  document.body.appendChild(a);
  a.click();
  a.remove();
  URL.revokeObjectURL(url);
}

function slugify(name: string) {
  return (
    name
      .toLowerCase()
      .replace(/[^\w\s-]/g, '')
      .trim()
      .replace(/\s+/g, '-')
      .slice(0, 60) || 'script'
  );
}
