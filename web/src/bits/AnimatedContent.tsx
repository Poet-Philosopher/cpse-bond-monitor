// Adapted from React Bits "Animated Content" (scroll or mount trigger, fade + rise). https://reactbits.dev
import { useLayoutEffect, useRef, type CSSProperties, type ReactNode } from 'react'
import { gsap } from 'gsap'
import { ScrollTrigger } from 'gsap/ScrollTrigger'

gsap.registerPlugin(ScrollTrigger)

interface Props {
  children?: ReactNode
  distance?: number
  duration?: number
  ease?: string
  delay?: number
  stagger?: number
  threshold?: number
  trigger?: 'scroll' | 'mount'
  className?: string
  style?: CSSProperties
}

export default function AnimatedContent({
  children, distance = 24, duration = 0.8, ease = 'power3.out', delay = 0, stagger = 0,
  threshold = 0.12, trigger = 'scroll', className = '', style,
}: Props) {
  const ref = useRef<HTMLDivElement>(null)

  useLayoutEffect(() => {
    const el = ref.current
    if (!el) return
    const reduce = window.matchMedia?.('(prefers-reduced-motion: reduce)').matches
    const ctx = gsap.context(() => {
      gsap.set(el, { visibility: 'visible' })
      if (reduce) return
      const targets = stagger > 0 && el.children.length ? Array.from(el.children) : [el]
      const tl = gsap.timeline({ paused: true, onComplete: () => { gsap.set(targets, { clearProps: 'transform,opacity' }) } })
      tl.fromTo(targets, { y: distance, opacity: 0 },
        { y: 0, opacity: 1, duration, ease, stagger: stagger > 0 ? { each: stagger } : 0 }, Math.max(delay, 0))
      if (trigger === 'mount') { tl.play(); return }
      ScrollTrigger.create({
        trigger: el, start: `top ${(1 - threshold) * 100}%`, once: true, onEnter: () => tl.play(),
      })
    }, el)
    return () => ctx.revert()
  }, [distance, duration, ease, delay, stagger, threshold, trigger])

  return (
    <div ref={ref} className={`ac-hidden ${className}`} style={style}>
      {children}
    </div>
  )
}
