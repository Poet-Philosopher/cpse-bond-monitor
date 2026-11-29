import { useHashRoute } from './lib'
import Landing from './Landing'
import Shell from './app/Shell'

export default function App() {
  const [route, go] = useHashRoute()
  if (route.startsWith('/app')) return <Shell route={route} go={go} />
  return <Landing />
}
