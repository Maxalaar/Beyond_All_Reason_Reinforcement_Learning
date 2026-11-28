// Shared look of the architecture diagrams (architecture.typ, proposed_architecture.typ).

#import "@preview/fletcher:0.5.8" as fletcher: diagram, node, edge



// A diagram scaled down to the room left on its page (A4 landscape), never up.
#let fit(body) = block(height: 1fr, width: 100%, layout(size => {
  let natural = measure(body)
  let factor = calc.min(1.0, size.width / natural.width, size.height / natural.height)
  align(center + horizon, scale(factor * 100%, body, reflow: true))
}))
// The page and text of a diagram document: `#show: diagram-document` at its top.
#let diagram-document(body) = {
  set page(paper: "a4", flipped: true, margin: 1.2cm)
  set text(size: 9pt, font: "New Computer Modern")
  body
}

// Colours by role.
#let input-colour = rgb("#e8eef7")
#let level1-colour = rgb("#dcefdc")
#let level2-colour = rgb("#fde9c9")
#let level3-colour = rgb("#e6dcf2")
#let head-colour = rgb("#f6d6d6")
#let token-colour = white

// The text of a box spanning several columns (enclose): of no width for the grid, so that it widens no column.
#let span(body, height: 2.8em) = box(width: 0pt, height: height, place(center + horizon, box(width: 30cm, align(center, body))))

#let shape(size) = text(size: 7.5pt, fill: luma(90), size)

#let box-node(position, body, name, fill, ..arguments) = node(
  position, body, name: name, fill: fill, stroke: 0.6pt, corner-radius: 3pt, inset: 6pt, ..arguments,
)
#let token-node(position, body, name, ..arguments) = node(
  position, body, name: name, fill: token-colour, stroke: (paint: luma(120), dash: "dashed", thickness: 0.5pt),
  corner-radius: 8pt, inset: 4pt, ..arguments,
)

