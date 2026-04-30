'use client'

import { useState, useEffect } from 'react'
import axios from 'axios'
import { WeatherData, Recommendation } from '@/app/page'

// Type for district auto-fill values (Requirements: 6.1, 6.5)
export type DistrictAutoFill = {
  nitrogen?: number
  phosphorus?: number
  potassium?: number
  ph?: number
  temperature?: number
  humidity?: number
  rainfall?: number
}

type Props = {
  weather: WeatherData | null
  onResults: (recs: Recommendation[], top: string) => void
  districtData?: Partial<DistrictAutoFill>
}

type FormData = {
  nitrogen: string
  phosphorus: string
  potassium: string
  temperature: string
  humidity: string
  rainfall: string
  ph: string
}

const FIELDS = [
  { key: 'nitrogen',    label: 'Nitrogen (N)',    unit: 'kg/ha', min: 0, max: 140, hint: '0–140' },
  { key: 'phosphorus',  label: 'Phosphorus (P)',  unit: 'kg/ha', min: 0, max: 145, hint: '0–145' },
  { key: 'potassium',   label: 'Potassium (K)',   unit: 'kg/ha', min: 0, max: 205, hint: '0–205' },
  { key: 'temperature', label: 'Temperature',     unit: '°C',    min: 0, max: 50,  hint: '0–50' },
  { key: 'humidity',    label: 'Humidity',        unit: '%',     min: 0, max: 100, hint: '0–100' },
  { key: 'rainfall',    label: 'Rainfall',        unit: 'mm',    min: 0, max: 3000,hint: '0–3000' },
  { key: 'ph',          label: 'Soil pH',         unit: '',      min: 0, max: 14,  hint: '0–14' },
] as const

type FieldKey = typeof FIELDS[number]['key']

export default function SoilForm({ weather, onResults, districtData }: Props) {
  const [form, setForm] = useState<FormData>({
    nitrogen: '', phosphorus: '', potassium: '',
    temperature: '', humidity: '', rainfall: '', ph: '',
  })
  // Track which fields were auto-filled (Requirements: 6.1, 6.2, 6.4)
  const [autoFilledFields, setAutoFilledFields] = useState<Set<string>>(new Set())
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')

  // Auto-fill temperature and humidity from weather (lower priority than districtData)
  useEffect(() => {
    if (weather) {
      setForm(f => ({
        ...f,
        temperature: String(weather.temp),
        humidity: String(weather.humidity),
      }))
      setAutoFilledFields(prev => {
        const next = new Set(prev)
        next.add('temperature')
        next.add('humidity')
        return next
      })
    }
  }, [weather])

  // Auto-fill from district data — takes precedence over weather (Requirement 6.1, 6.5)
  useEffect(() => {
    if (!districtData) return

    const updates: Partial<FormData> = {}
    const newAutoKeys: string[] = []

    for (const key of Object.keys(districtData) as Array<keyof DistrictAutoFill>) {
      const value = districtData[key]
      if (value !== undefined && value !== null) {
        updates[key as FieldKey] = String(value)
        newAutoKeys.push(key)
      }
    }

    if (newAutoKeys.length === 0) return

    setForm(f => ({ ...f, ...updates }))
    setAutoFilledFields(prev => {
      const next = new Set(prev)
      for (const k of newAutoKeys) next.add(k)
      return next
    })
  }, [districtData])

  // When user edits a field, remove it from autoFilledFields (Requirement 6.4)
  function handleChange(key: string, value: string) {
    setForm(f => ({ ...f, [key]: value }))
    setAutoFilledFields(prev => {
      if (!prev.has(key)) return prev
      const next = new Set(prev)
      next.delete(key)
      return next
    })
  }

  async function handleSubmit(e: React.FormEvent) {
    e.preventDefault()
    setError('')

    // Validate — applies to both auto-filled and manually entered values (Requirement 6.5)
    for (const field of FIELDS) {
      const val = parseFloat(form[field.key])
      if (isNaN(val) || val < field.min || val > field.max) {
        setError(`${field.label} must be between ${field.min} and ${field.max}`)
        return
      }
    }

    setLoading(true)
    try {
      const payload = Object.fromEntries(
        FIELDS.map(f => [f.key, parseFloat(form[f.key])])
      )
      const res = await axios.post('/api/predict', payload)
      onResults(res.data.recommendations, res.data.top_crop)
      // Scroll to results
      setTimeout(() => {
        document.getElementById('results')?.scrollIntoView({ behavior: 'smooth' })
      }, 100)
    } catch (e: any) {
      const msg = e.response?.data?.detail || e.response?.data?.errors?.[0]?.msg || 'Prediction failed. Is the backend running?'
      setError(msg)
    } finally {
      setLoading(false)
    }
  }

  return (
    <div className="card">
      <h2 className="font-semibold text-gray-700 mb-4 flex items-center gap-2">
        <span>🌱</span> Soil Parameters
      </h2>

      {weather && (
        <div className="bg-green-50 border border-green-200 rounded-xl px-4 py-2.5 mb-4 text-xs text-green-700 flex items-center gap-2">
          <span>✓</span> Temperature & humidity auto-filled from {weather.city}
        </div>
      )}

      <form onSubmit={handleSubmit} className="space-y-3">
        <div className="grid grid-cols-2 gap-3">
          {FIELDS.map(field => {
            const isAutoFilled = autoFilledFields.has(field.key)
            return (
              <div key={field.key} className={field.key === 'ph' ? 'col-span-2' : ''}>
                <label className="block text-xs font-medium text-gray-600 mb-1">
                  {field.label}
                  {field.unit && <span className="text-gray-400 ml-1">({field.unit})</span>}
                  {/* Auto badge — shown when field is auto-filled (Requirement 6.3) */}
                  {isAutoFilled && (
                    <span className="ml-1.5 inline-flex items-center px-1.5 py-0.5 rounded text-[10px] font-medium bg-green-100 text-green-700 border border-green-300">
                      auto
                    </span>
                  )}
                </label>
                <input
                  type="number"
                  step="any"
                  placeholder={field.hint}
                  value={form[field.key]}
                  onChange={e => handleChange(field.key, e.target.value)}
                  // Apply tint when auto-filled; remove when user edits (Requirements 6.3, 6.4)
                  className={`input-field${isAutoFilled ? ' bg-green-50 border-green-300' : ''}`}
                  required
                />
              </div>
            )
          })}
        </div>

        {error && (
          <div className="bg-red-50 border border-red-200 rounded-xl px-4 py-3 text-xs text-red-600">
            {error}
          </div>
        )}

        <button type="submit" disabled={loading} className="btn-primary mt-2">
          {loading ? (
            <span className="flex items-center justify-center gap-2">
              <svg className="animate-spin h-4 w-4" viewBox="0 0 24 24" fill="none">
                <circle className="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" strokeWidth="4"/>
                <path className="opacity-75" fill="currentColor" d="M4 12a8 8 0 018-8v8z"/>
              </svg>
              Predicting...
            </span>
          ) : '🔍 Predict Best Crops'}
        </button>
      </form>
    </div>
  )
}
