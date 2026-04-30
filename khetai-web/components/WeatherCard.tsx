'use client'

import { useState } from 'react'
import { WeatherData } from '@/app/page'

type Props = {
  onWeatherLoad: (w: WeatherData) => void
}

export default function WeatherCard({ onWeatherLoad }: Props) {
  const [city, setCity] = useState('')
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')
  const [weather, setWeather] = useState<WeatherData | null>(null)

  async function fetchWeather(params: string) {
    setLoading(true)
    setError('')
    try {
      const res = await fetch(`/api/weather?${params}`)
      const data = await res.json()
      if (!res.ok) throw new Error(data.detail || 'Failed to fetch weather')
      setWeather(data)
      onWeatherLoad(data)
    } catch (e: any) {
      setError(e.message)
    } finally {
      setLoading(false)
    }
  }

  function fetchByCity() {
    if (!city.trim()) return
    fetchWeather(`city=${encodeURIComponent(city.trim())}`)
  }

  function fetchByLocation() {
    if (!navigator.geolocation) return setError('Geolocation not supported')
    setLoading(true)
    navigator.geolocation.getCurrentPosition(
      (pos) => fetchWeather(`lat=${pos.coords.latitude}&lon=${pos.coords.longitude}`),
      () => { setError('Location access denied'); setLoading(false) }
    )
  }

  return (
    <div className="card">
      <h2 className="font-semibold text-gray-700 mb-3 flex items-center gap-2">
        <span>🌤️</span> Weather
      </h2>

      <div className="flex gap-2 mb-3">
        <input
          className="input-field"
          placeholder="Enter city name..."
          value={city}
          onChange={(e) => setCity(e.target.value)}
          onKeyDown={(e) => e.key === 'Enter' && fetchByCity()}
        />
        <button
          onClick={fetchByCity}
          disabled={loading || !city.trim()}
          className="bg-primary text-white px-4 rounded-xl text-sm font-medium hover:bg-green-800 transition-colors disabled:opacity-50 whitespace-nowrap"
        >
          {loading ? '...' : 'Search'}
        </button>
      </div>

      <button
        onClick={fetchByLocation}
        disabled={loading}
        className="w-full border border-primary text-primary rounded-xl py-2.5 text-sm font-medium hover:bg-green-50 transition-colors disabled:opacity-50 flex items-center justify-center gap-2"
      >
        <span>📍</span> Use My Location
      </button>

      {error && <p className="text-red-500 text-xs mt-2">{error}</p>}

      {weather && (
        <div className="mt-4 bg-gradient-to-r from-green-50 to-sky-50 rounded-xl p-4 flex items-center gap-4">
          <img
            src={`https://openweathermap.org/img/wn/${weather.icon}@2x.png`}
            alt={weather.description}
            className="w-14 h-14"
          />
          <div>
            <p className="font-bold text-gray-800 text-lg">{weather.city}</p>
            <p className="text-3xl font-bold text-primary">{weather.temp}°C</p>
            <p className="text-xs text-gray-500 capitalize">{weather.description} · {weather.humidity}% humidity</p>
          </div>
        </div>
      )}
    </div>
  )
}
