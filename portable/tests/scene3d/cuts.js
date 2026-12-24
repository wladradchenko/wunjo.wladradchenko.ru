// SPDX-License-Identifier: GPL-3.0-only
// Each row of a nine-frame board should have exactly one centred colour.
function scene({box,cuts}) {
    box('red',[-8,0,0],[1.3,1.3,1.3],'#ff0000')
    box('green',[0,0,0],[1.3,1.3,1.3],'#00dd44')
    box('blue',[8,0,0],[1.3,1.3,1.3],'#145eff')
    // White bars above the cubes expose inverted framebuffer readbacks.
    for(const x of [-8,0,8]) box('top'+x,[x,.96,0],[.65,.22,.12],'#ffffff')
    cuts([[0,'red'],[3,'green',{lag:.2}],[6,'blue',{lag:.5}]])
}
