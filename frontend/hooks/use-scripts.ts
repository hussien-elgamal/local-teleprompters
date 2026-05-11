'use client';

import { useCallback, useEffect, useState } from 'react';

export type Script = {
  id: string;
  name: string;
  content: string;
  updatedAt: number;
};

async function fetchJson<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, {
    ...init,
    cache: 'no-store',
    headers: { 'Content-Type': 'application/json', ...(init?.headers ?? {}) },
  });
  if (!res.ok) {
    throw new Error(`${init?.method ?? 'GET'} ${url} → ${res.status}`);
  }
  return res.json() as Promise<T>;
}

export function useScripts() {
  const [scripts, setScripts] = useState<Script[]>([]);
  const [hydrated, setHydrated] = useState(false);

  const refresh = useCallback(async () => {
    try {
      const data = await fetchJson<{ scripts: Script[] }>('/api/scripts');
      setScripts(data.scripts ?? []);
    } catch (err) {
      console.error('Failed to load scripts', err);
    } finally {
      setHydrated(true);
    }
  }, []);

  useEffect(() => {
    refresh();
  }, [refresh]);

  const createScript = useCallback(
    async (input: { name: string; content: string }): Promise<Script | null> => {
      try {
        const data = await fetchJson<{ script: Script }>('/api/scripts', {
          method: 'POST',
          body: JSON.stringify(input),
        });
        setScripts((prev) => [data.script, ...prev]);
        return data.script;
      } catch (err) {
        console.error('Failed to create script', err);
        return null;
      }
    },
    []
  );

  const updateScript = useCallback(
    async (id: string, patch: Partial<Pick<Script, 'name' | 'content'>>) => {
      try {
        const data = await fetchJson<{ script: Script }>(`/api/scripts/${id}`, {
          method: 'PUT',
          body: JSON.stringify(patch),
        });
        setScripts((prev) => prev.map((s) => (s.id === id ? data.script : s)));
      } catch (err) {
        console.error('Failed to update script', err);
      }
    },
    []
  );

  const deleteScript = useCallback(
    async (id: string) => {
      // Optimistic: drop from UI now, refetch on failure.
      const snapshot = scripts;
      setScripts((prev) => prev.filter((s) => s.id !== id));
      try {
        await fetchJson(`/api/scripts/${id}`, { method: 'DELETE' });
      } catch (err) {
        console.error('Failed to delete script', err);
        setScripts(snapshot);
      }
    },
    [scripts]
  );

  const getScript = useCallback((id: string) => scripts.find((s) => s.id === id), [scripts]);

  return {
    scripts: [...scripts].sort((a, b) => b.updatedAt - a.updatedAt),
    hydrated,
    createScript,
    updateScript,
    deleteScript,
    getScript,
  };
}
