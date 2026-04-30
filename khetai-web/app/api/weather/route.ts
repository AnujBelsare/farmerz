import { NextRequest, NextResponse } from 'next/server'

export async function GET(req: NextRequest) {
  const { searchParams } = new URL(req.url)
  const city = searchParams.get('city')
  const lat  = searchParams.get('lat')
  const lon  = searchParams.get('lon')

  if (!city && (!lat || !lon)) {
    return NextResponse.json({ detail: 'Provide city or lat/lon' }, { status: 400 })
  }

  const params = new URLSearchParams({ appid: process.env.OPENWEATHER_KEY!, units: 'metric' })
  if (city) params.set('q', city)
  else { params.set('lat', lat!); params.set('lon', lon!) }

  try {
    const res = await fetch(`https://api.openweathermap.org/data/2.5/weather?${params}`)
    if (!res.ok) {
      const err = await res.json()
      return NextResponse.json({ detail: err.message || 'City not found' }, { status: res.status })
    }
    const data = await res.json()
    return NextResponse.json({
      city:        data.name,
      temp:        Math.round(data.main.temp),
      humidity:    data.main.humidity,
      description: data.weather[0].description,
      icon:        data.weather[0].icon,
    })
  } catch {
    return NextResponse.json({ detail: 'Weather service unavailable' }, { status: 502 })
  }
}
