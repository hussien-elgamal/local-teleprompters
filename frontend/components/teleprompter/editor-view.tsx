'use client';

import { useState } from 'react';
import { Save, X } from 'lucide-react';
import { Button } from '@/components/ui/button';
import type { Script } from '@/hooks/use-scripts';

interface EditorViewProps {
  script: Script | null;
  onSave: (input: { id: string | null; name: string; content: string }) => void;
  onCancel: () => void;
}

export function EditorView({ script, onSave, onCancel }: EditorViewProps) {
  const [name, setName] = useState(script?.name ?? '');
  const [content, setContent] = useState(script?.content ?? '');

  const handleSave = () => {
    if (!name.trim() && !content.trim()) return;
    onSave({ id: script?.id ?? null, name, content });
  };

  return (
    <div className="mx-auto flex h-svh w-full max-w-3xl flex-col gap-4 px-6 py-10">
      <header className="flex items-center justify-between">
        <h2 className="text-xl font-semibold">{script ? 'Edit script' : 'New script'}</h2>
        <div className="flex gap-2">
          <Button variant="ghost" onClick={onCancel}>
            <X /> Cancel
          </Button>
          <Button onClick={handleSave}>
            <Save /> Save
          </Button>
        </div>
      </header>

      <input
        value={name}
        onChange={(e) => setName(e.target.value)}
        placeholder="Script title"
        className="border-input bg-background focus-visible:border-ring focus-visible:ring-ring/50 w-full rounded-md border px-3 py-2 text-lg font-medium outline-none focus-visible:ring-[3px]"
      />

      <textarea
        value={content}
        onChange={(e) => setContent(e.target.value)}
        placeholder="Paste or type your script here. Plain text is fine; one paragraph per blank line."
        className="border-input bg-background focus-visible:border-ring focus-visible:ring-ring/50 min-h-0 w-full flex-1 resize-none rounded-md border p-4 font-mono text-sm leading-relaxed outline-none focus-visible:ring-[3px]"
      />
    </div>
  );
}
