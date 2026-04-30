import { NextRequest, NextResponse } from 'next/server'

const RANGES: Record<string, [number, number]> = {
  nitrogen:    [0, 140],
  phosphorus:  [0, 145],
  potassium:   [0, 205],
  temperature: [0, 50],
  humidity:    [0, 100],
  rainfall:    [0, 3000],
  ph:          [0, 14],
}

export async function POST(req: NextRequest) {
  let body: Record<string, number>
  try { body = await req.json() } catch {
    return NextResponse.json({ detail: 'Invalid JSON' }, { status: 400 })
  }

  // Validate
  for (const [key, [min, max]] of Object.entries(RANGES)) {
    const val = body[key]
    if (val === undefined || isNaN(val) || val < min || val > max) {
      return NextResponse.json(
        { detail: `${key} must be between ${min} and ${max}` },
        { status: 400 }
      )
    }
  }

  try {
    const res = await fetch(`${process.env.DISTRICT_SERVICE_URL}/predict`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    })
    if (!res.ok) {
      const err = await res.json()
      return NextResponse.json({ detail: err.detail || 'Prediction failed' }, { status: res.status })
    }
    const data = await res.json()
    return NextResponse.json(data)
  } catch {
    return NextResponse.json({ detail: 'AI model unavailable. Make sure FastAPI is running on port 8000.' }, { status: 503 })
  }
}
