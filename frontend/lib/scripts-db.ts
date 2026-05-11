import fs from 'node:fs';
import path from 'node:path';
import Database from 'better-sqlite3';
import { SAMPLE_SCRIPT_CONTENT, SAMPLE_SCRIPT_NAME } from '@/lib/teleprompter/sample-script';

export type Script = {
  id: string;
  name: string;
  content: string;
  updatedAt: number;
};

type ScriptRow = {
  id: string;
  name: string;
  content: string;
  updated_at: number;
};

const DB_PATH = process.env.SCRIPTS_DB_PATH ?? path.join(process.cwd(), 'data', 'scripts.db');

let db: Database.Database | null = null;

function newId(): string {
  return `s_${Math.random().toString(36).slice(2, 10)}${Date.now().toString(36)}`;
}

function rowToScript(row: ScriptRow): Script {
  return {
    id: row.id,
    name: row.name,
    content: row.content,
    updatedAt: row.updated_at,
  };
}

function getDb(): Database.Database {
  if (db) return db;

  fs.mkdirSync(path.dirname(DB_PATH), { recursive: true });
  db = new Database(DB_PATH);
  db.pragma('journal_mode = WAL');
  db.exec(`
    CREATE TABLE IF NOT EXISTS scripts (
      id TEXT PRIMARY KEY,
      name TEXT NOT NULL,
      content TEXT NOT NULL,
      updated_at INTEGER NOT NULL
    );
  `);

  const row = db.prepare('SELECT COUNT(*) AS c FROM scripts').get() as { c: number };
  if (row.c === 0) {
    db.prepare('INSERT INTO scripts (id, name, content, updated_at) VALUES (?, ?, ?, ?)').run(
      newId(),
      SAMPLE_SCRIPT_NAME,
      SAMPLE_SCRIPT_CONTENT,
      Date.now()
    );
  }

  return db;
}

export function listScripts(): Script[] {
  const rows = getDb()
    .prepare('SELECT id, name, content, updated_at FROM scripts ORDER BY updated_at DESC')
    .all() as ScriptRow[];
  return rows.map(rowToScript);
}

export function createScript(input: { name: string; content: string }): Script {
  const id = newId();
  const now = Date.now();
  const name = (input.name ?? '').trim() || 'Untitled script';
  const content = input.content ?? '';
  getDb()
    .prepare('INSERT INTO scripts (id, name, content, updated_at) VALUES (?, ?, ?, ?)')
    .run(id, name, content, now);
  return { id, name, content, updatedAt: now };
}

export function updateScript(
  id: string,
  patch: { name?: string; content?: string }
): Script | null {
  const d = getDb();
  const existing = d
    .prepare('SELECT id, name, content, updated_at FROM scripts WHERE id = ?')
    .get(id) as ScriptRow | undefined;
  if (!existing) return null;

  const now = Date.now();
  const nextName = patch.name !== undefined ? patch.name.trim() || existing.name : existing.name;
  const nextContent = patch.content !== undefined ? patch.content : existing.content;

  d.prepare('UPDATE scripts SET name = ?, content = ?, updated_at = ? WHERE id = ?').run(
    nextName,
    nextContent,
    now,
    id
  );

  return { id, name: nextName, content: nextContent, updatedAt: now };
}

export function deleteScript(id: string): boolean {
  const info = getDb().prepare('DELETE FROM scripts WHERE id = ?').run(id);
  return info.changes > 0;
}
