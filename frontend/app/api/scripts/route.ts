import { NextResponse } from 'next/server';
import { createScript, listScripts } from '@/lib/scripts-db';

export const dynamic = 'force-dynamic';

export async function GET() {
  return NextResponse.json({ scripts: listScripts() });
}

export async function POST(req: Request) {
  let body: unknown;
  try {
    body = await req.json();
  } catch {
    return NextResponse.json({ error: 'invalid JSON body' }, { status: 400 });
  }

  const b = body as { name?: unknown; content?: unknown } | null;
  if (typeof b?.content !== 'string') {
    return NextResponse.json({ error: 'content (string) is required' }, { status: 400 });
  }

  const script = createScript({
    name: typeof b.name === 'string' ? b.name : '',
    content: b.content,
  });
  return NextResponse.json({ script });
}
