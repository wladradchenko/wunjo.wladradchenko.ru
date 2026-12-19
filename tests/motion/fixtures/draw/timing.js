import {bezier} from 'wunjo'
export const rise = bezier(.22, 1, .36, 1)
export const reveal = (f, start, end) => rise(tween(f, start, end))
