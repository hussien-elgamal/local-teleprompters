'use client';

import { useState } from 'react';
import { AnimatePresence, motion } from 'motion/react';
import { EditorView } from '@/components/teleprompter/editor-view';
import { LibraryView } from '@/components/teleprompter/library-view';
import { PrompterView } from '@/components/teleprompter/prompter-view';
import { type Script, useScripts } from '@/hooks/use-scripts';

type View =
  | { kind: 'library' }
  | { kind: 'editor'; script: Script | null }
  | { kind: 'prompter'; script: Script };

const MOTION = {
  variants: {
    hidden: { opacity: 0 },
    visible: { opacity: 1 },
  },
  initial: 'hidden',
  animate: 'visible',
  exit: 'hidden',
  transition: { duration: 0.25, ease: 'easeOut' as const },
};

export function ViewController() {
  const { scripts, hydrated, createScript, updateScript, deleteScript } = useScripts();
  const [view, setView] = useState<View>({ kind: 'library' });

  if (!hydrated) {
    return <div className="h-svh" />;
  }

  const handleSave = (input: { id: string | null; name: string; content: string }) => {
    if (input.id) {
      updateScript(input.id, { name: input.name, content: input.content });
    } else {
      createScript({ name: input.name, content: input.content });
    }
    setView({ kind: 'library' });
  };

  return (
    <AnimatePresence mode="wait">
      {view.kind === 'library' && (
        <motion.div key="library" {...MOTION} className="h-svh overflow-hidden">
          <LibraryView
            scripts={scripts}
            onOpen={(script) => setView({ kind: 'prompter', script })}
            onEdit={(script) => setView({ kind: 'editor', script })}
            onDelete={(script) => deleteScript(script.id)}
            onCreate={() => setView({ kind: 'editor', script: null })}
            onImport={(input) => {
              createScript(input);
            }}
          />
        </motion.div>
      )}

      {view.kind === 'editor' && (
        <motion.div key="editor" {...MOTION} className="h-svh overflow-hidden">
          <EditorView
            script={view.script}
            onSave={handleSave}
            onCancel={() => setView({ kind: 'library' })}
          />
        </motion.div>
      )}

      {view.kind === 'prompter' && (
        <motion.div key="prompter" {...MOTION}>
          <PrompterView script={view.script} onExit={() => setView({ kind: 'library' })} />
        </motion.div>
      )}
    </AnimatePresence>
  );
}
