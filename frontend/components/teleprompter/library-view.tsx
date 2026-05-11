'use client';

import { useRef } from 'react';
import { Download, FilePlus2, FileText, Pencil, Play, Trash2, Upload } from 'lucide-react';
import { Button } from '@/components/ui/button';
import type { Script } from '@/hooks/use-scripts';
import { downloadScriptAsMarkdown, readMarkdownFile } from '@/lib/teleprompter/markdown';

interface LibraryViewProps {
  scripts: Script[];
  onOpen: (script: Script) => void;
  onEdit: (script: Script) => void;
  onDelete: (script: Script) => void;
  onCreate: () => void;
  onImport: (input: { name: string; content: string }) => void;
}

function formatUpdated(ts: number): string {
  const d = new Date(ts);
  return d.toLocaleString(undefined, {
    year: 'numeric',
    month: 'short',
    day: 'numeric',
    hour: 'numeric',
    minute: '2-digit',
  });
}

function wordCount(text: string): number {
  const trimmed = text.trim();
  if (!trimmed) return 0;
  return trimmed.split(/\s+/).length;
}

export function LibraryView({
  scripts,
  onOpen,
  onEdit,
  onDelete,
  onCreate,
  onImport,
}: LibraryViewProps) {
  const fileInputRef = useRef<HTMLInputElement>(null);

  const handleImportClick = () => fileInputRef.current?.click();

  const handleFileChange = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    e.target.value = '';
    if (!file) return;
    const parsed = await readMarkdownFile(file);
    onImport(parsed);
  };

  return (
    <div className="mx-auto flex max-h-svh w-full max-w-3xl flex-col gap-6 px-6 py-16">
      <header className="flex items-end justify-between gap-4">
        <div>
          <h1 className="text-3xl font-semibold tracking-tight">Teleprompter</h1>
          <p className="text-muted-foreground mt-1 text-sm">
            Pick a script and start reading. The prompter scrolls to match your voice using a local
            Nemotron speech-streaming model.
          </p>
        </div>
        <div className="flex shrink-0 gap-2">
          <Button variant="outline" onClick={handleImportClick}>
            <Upload /> Import
          </Button>
          <Button onClick={onCreate}>
            <FilePlus2 /> New script
          </Button>
          <input
            ref={fileInputRef}
            type="file"
            accept=".md,.markdown,.txt,text/markdown,text/plain"
            className="hidden"
            onChange={handleFileChange}
          />
        </div>
      </header>

      <ul className="flex flex-col gap-2 overflow-y-auto">
        {scripts.map((script) => (
          <li
            key={script.id}
            className="group border-border bg-card hover:border-foreground/20 flex items-center gap-4 rounded-lg border px-4 py-3 transition-colors"
          >
            <FileText className="text-muted-foreground size-5 shrink-0" />
            <div className="min-w-0 flex-1">
              <div className="truncate font-medium">{script.name}</div>
              <div className="text-muted-foreground mt-0.5 text-xs">
                {wordCount(script.content)} words · updated {formatUpdated(script.updatedAt)}
              </div>
            </div>
            <div className="flex shrink-0 gap-1">
              <Button
                size="icon-sm"
                variant="ghost"
                aria-label="Edit script"
                title="Edit"
                onClick={() => onEdit(script)}
              >
                <Pencil />
              </Button>
              <Button
                size="icon-sm"
                variant="ghost"
                aria-label="Export as markdown"
                title="Export as markdown"
                onClick={() => downloadScriptAsMarkdown(script)}
              >
                <Download />
              </Button>
              <Button
                size="icon-sm"
                variant="ghost"
                aria-label="Delete script"
                title="Delete"
                onClick={() => {
                  if (confirm(`Delete "${script.name}"?`)) onDelete(script);
                }}
              >
                <Trash2 />
              </Button>
              <Button size="sm" onClick={() => onOpen(script)}>
                <Play /> Open
              </Button>
            </div>
          </li>
        ))}
        {scripts.length === 0 && (
          <li className="text-muted-foreground rounded-lg border border-dashed p-10 text-center text-sm">
            No scripts yet. Create one, or import a Markdown file.
          </li>
        )}
      </ul>
    </div>
  );
}
