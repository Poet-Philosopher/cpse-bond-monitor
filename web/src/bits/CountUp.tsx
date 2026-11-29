// Adapted from React Bits "Count Up" (count mode). https://reactbits.dev
import { animate, cubicBezier, useInView } from 'motion/react'
import { useCallback, useEffect, useLayoutEffect, useRef, type CSSProperties } from 'react'

type Easing = 'easeOut' | 'linear' | 'expo'

interface CountUpProps {
  to: number
  from?: number
  delay?: number
  duration?: number
  className?: string
  style?: CSSProperties
  startWhen?: boolean
  separator?: string
  prefix?: string
  suffix?: string
  easing?: Easing
  decimals?: number
  trigger?: 'view' | 'load'
}

const EASINGS: Record<Easing, (t: number) => number> = {
  linear: (t) => t,
  easeOut: cubicBezier(0.33, 1, 0.68, 1),
  expo: (t) => (t >= 1 ? 1 : (1 - Math.pow(2, -10 * t)) / (1 - Math.pow(2, -10))),
}

const useIsoLayoutEffect = typeof window !== 'undefined' ? useLayoutEffect : useEffect

const decimalsOf = (n: number) => {
  const s = n.toString()
  return s.includes('.') ? s.split('.')[1].length : 0
}

export default function CountUp({
  to, from = 0, delay = 0, duration = 1.4, className = '', style, startWhen = true,
  separator = '', prefix = '', suffix = '', easing = 'easeOut', decimals, trigger = 'view',
}: CountUpProps) {
  const ref = useRef<HTMLSpanElement>(null)
  const textRef = useRef<HTMLSpanElement>(null)
  const isInView = useInView(ref, { once: true, margin: '0px' })
  const active = trigger === 'load' || isInView
  const places = decimals ?? Math.max(decimalsOf(from), decimalsOf(to))

  const format = useCallback(
    (v: number) => {
      const [int, frac] = Math.abs(v).toFixed(places).split('.')
      const grouped = separator ? int.replace(/\B(?=(\d{3})+(?!\d))/g, separator) : int
      return `${prefix}${v < 0 ? '-' : ''}${grouped}${frac ? `.${frac}` : ''}${suffix}`
    },
    [places, separator, prefix, suffix],
  )

  useIsoLayoutEffect(() => {
    if (textRef.current) textRef.current.textContent = format(from)
  }, [from, format])

  useEffect(() => {
    if (!active || !startWhen || !textRef.current) return
    if (window.matchMedia?.('(prefers-reduced-motion: reduce)').matches) {
      textRef.current.textContent = format(to)
      return
    }
    const controls = animate(from, to, {
      duration, delay, ease: EASINGS[easing],
      onUpdate: (v) => { if (textRef.current) textRef.current.textContent = format(v) },
      onComplete: () => { if (textRef.current) textRef.current.textContent = format(to) },
    })
    return () => controls.stop()
  }, [active, startWhen, from, to, duration, delay, easing, format])

  return (
    <span className={`tabular ${className}`} ref={ref} style={style}>
      <span ref={textRef}>{format(from)}</span>
    </span>
  )
}
