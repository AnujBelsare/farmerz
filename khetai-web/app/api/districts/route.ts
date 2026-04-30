import { NextRequest, NextResponse } from 'next/server'

export async function GET(req: NextRequest) {
  const { searchParams } = new URL(req.url)
  const state = searchParams.get('state')

  if (!state) {
    return NextResponse.json({ detail: 'state query parameter is required' }, { status: 422 })
  }

  try {
    const res = await fetch(
      `${process.env.DISTRICT_SERVICE_URL}/districts?state=${encodeURIComponent(state)}`
    )
    const data = await res.json()
    return NextResponse.json(data, { status: res.status })
  } catch {
    return NextResponse.json({ detail: 'District service unavailable' }, { status: 502 })
  }
}
