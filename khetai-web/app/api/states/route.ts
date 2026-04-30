import { NextResponse } from 'next/server'

export async function GET() {
  try {
    const res = await fetch(`${process.env.DISTRICT_SERVICE_URL}/states`)
    const data = await res.json()
    return NextResponse.json(data, { status: res.status })
  } catch {
    return NextResponse.json({ detail: 'District service unavailable' }, { status: 502 })
  }
}
