import { NextResponse } from 'next/server';
import { deleteScript, updateScript } from '@/lib/scripts-db';

export const dynamic = 'force-dynamic';

export async function PUT(
  req: Request,
  { params }: { params: Promise<{ id: string }> }
) {
  const { id } = await params;
  let body: unknown;
  try {
    body = await req.json();
  } catch {
    return NextResponse.json({ error: 'invalid JSON body' }, { status: 400 });
  }

  const b = body as { name?: unknown; content?: unknown } | null;
  const patch: { name?: string; content?: string } = {};
  if (typeof b?.name === 'string') patch.name = b.name;
  if (typeof b?.content === 'string') patch.content = b.content;

  const script = updateScript(id, patch);
  if (!script) {
    return NextResponse.json({ error: 'not found' }, { status: 404 });
  }
  return NextResponse.json({ script });
}

export async function DELETE(
  _req: Request,
  { params }: { params: Promise<{ id: string }> }
) {
  const { id } = await params;
  const ok = deleteScript(id);
  if (!ok) {
    return NextResponse.json({ error: 'not found' }, { status: 404 });
  }
  return NextResponse.json({ ok: true });
}
