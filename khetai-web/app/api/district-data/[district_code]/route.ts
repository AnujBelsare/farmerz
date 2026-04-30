import { NextRequest, NextResponse } from 'next/server'

export async function GET(
  req: NextRequest,
  { params }: { params: { district_code: string } }
) {
  const { searchParams } = new URL(req.url)
  const lat = searchParams.get('lat')
  const lon = searchParams.get('lon')

  const upstreamParams = new URLSearchParams()
  if (lat) upstreamParams.set('lat', lat)
  if (lon) upstreamParams.set('lon', lon)

  const query = upstreamParams.toString()
  const url = `${process.env.DISTRICT_SERVICE_URL}/district-data/${params.district_code}${query ? `?${query}` : ''}`

  try {
    const res = await fetch(url)
    const data = await res.json()
    return NextResponse.json(data, { status: res.status })
  } catch {
    return NextResponse.json({ detail: 'District service unavailable' }, { status: 502 })
  }
}
