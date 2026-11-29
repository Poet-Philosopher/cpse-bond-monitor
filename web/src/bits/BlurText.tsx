// Adapted from React Bits "Blur Text" (blur effect, words/letters, view/load trigger). https://reactbits.dev
import { motion, MotionConfig } from 'motion/react'
import { useEffect, useMemo, useRef, useState } from 'react'

interface BlurTextProps {
  text: string
  delay?: number
  className?: string
  animateBy?: 'words' | 'letters'
  direction?: 'top' | 'bottom'
  threshold?: number
  stepDuration?: number
  blur?: number
  distance?: number
  trigger?: 'view' | 'load'
  as?: 'h1' | 'h2' | 'p'
}

export default function BlurText({
  text, delay = 70, className = '', animateBy = 'words', direction = 'bottom',
  threshold = 0.1, stepDuration = 0.5, blur = 8, distance = 14, trigger = 'view', as = 'p',
}: BlurTextProps) {
  const ref = useRef<HTMLElement>(null)
  const [shown, setShown] = useState(trigger === 'load')
  const sign = direction === 'top' ? -1 : 1

  const pieces = useMemo(() => {
    const words = text.split(' ')
    return animateBy === 'words'
      ? words.map((w, i) => (i === words.length - 1 ? w : `${w} `))
      : Array.from(text).map((c) => (c === ' ' ? ' ' : c))
  }, [text, animateBy])

  useEffect(() => {
    if (trigger === 'load' || !ref.current) return
    const io = new IntersectionObserver(([e]) => {
      if (e.isIntersecting) { setShown(true); io.disconnect() }
    }, { threshold })
    io.observe(ref.current)
    return () => io.disconnect()
  }, [trigger, threshold])

  const Tag = motion[as] as typeof motion.p
  return (
    <MotionConfig reducedMotion="user">
      <Tag ref={ref as never} className={`blur-text ${className}`}>
        <span className="sr-only">{text}</span>
        {pieces.map((p, i) => (
          <motion.span
            key={i}
            aria-hidden="true"
            className="blur-piece"
            initial={{ filter: `blur(${blur}px)`, opacity: 0, y: sign * distance }}
            animate={shown
              ? { filter: ['blur(' + blur + 'px)', 'blur(' + blur / 2 + 'px)', 'blur(0px)'], opacity: [0, 0.6, 1], y: [sign * distance, -sign * 2, 0] }
              : undefined}
            transition={{ duration: stepDuration * 2, times: [0, 0.5, 1], ease: [0.33, 1, 0.68, 1], delay: (i * delay) / 1000 }}
          >
            {p}
          </motion.span>
        ))}
      </Tag>
    </MotionConfig>
  )
}
