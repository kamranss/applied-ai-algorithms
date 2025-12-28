"""
Fill a crossword structure using CSP with node/arc consistency and backtracking.
"""

import sys

from crossword import *
import copy


class CrosswordCreator():

    def __init__(self, crossword):
        """
        Set up crossword variables and domains.
        """
        self.crossword = crossword
        self.domains = {
            var: self.crossword.words.copy()
            for var in self.crossword.variables
        }

    def letter_grid(self, assignment):
        """
        Return a grid of letters for a partial or full assignment.
        """
        letters = [
            [None for _ in range(self.crossword.width)]
            for _ in range(self.crossword.height)
        ]
        for variable, word in assignment.items():
            direction = variable.direction
            for k in range(len(word)):
                i = variable.i + (k if direction == Variable.DOWN else 0)
                j = variable.j + (k if direction == Variable.ACROSS else 0)
                letters[i][j] = word[k]
        return letters

    def print(self, assignment):
        """
        Print crossword assignment to the terminal.
        """
        letters = self.letter_grid(assignment)
        for i in range(self.crossword.height):
            for j in range(self.crossword.width):
                if self.crossword.structure[i][j]:
                    print(letters[i][j] or " ", end="")
                else:
                    print("█", end="")
            print()

    def save(self, assignment, filename):
        """
        Save crossword assignment to an image file.
        """
        from PIL import Image, ImageDraw, ImageFont
        cell_size = 100
        cell_border = 2
        interior_size = cell_size - 2 * cell_border
        letters = self.letter_grid(assignment)

        # Create a blank canvas
        img = Image.new(
            "RGBA",
            (self.crossword.width * cell_size,
             self.crossword.height * cell_size),
            "black"
        )
        font = ImageFont.truetype("assets/fonts/OpenSans-Regular.ttf", 80)
        draw = ImageDraw.Draw(img)

        for i in range(self.crossword.height):
            for j in range(self.crossword.width):

                rect = [
                    (j * cell_size + cell_border,
                     i * cell_size + cell_border),
                    ((j + 1) * cell_size - cell_border,
                     (i + 1) * cell_size - cell_border)
                ]
                if self.crossword.structure[i][j]:
                    draw.rectangle(rect, fill="white")
                    if letters[i][j]:
                        _, _, w, h = draw.textbbox((0, 0), letters[i][j], font=font)
                        draw.text(
                            (rect[0][0] + ((interior_size - w) / 2),
                             rect[0][1] + ((interior_size - h) / 2) - 10),
                            letters[i][j], fill="black", font=font
                        )

        img.save(filename)

    def solve(self):
        """
        Enforce node/arc consistency then search for a complete assignment.
        """
        self.enforce_node_consistency()
        self.ac3()
        return self.backtrack(dict())

    def enforce_node_consistency(self):
        """
        Remove words from each domain that do not match variable length.
        """
        for var in self.domains:
            remove = set()
            for w in self.domains[var]:
                if len(w) != var.length:
                    remove.add(w)
            self.domains[var] -= remove

    def revise(self, x, y):
        """
        Ensure x's domain has a match in y's domain at their overlap.
        Return True if any values were removed.
        """
        overlap = self.crossword.overlaps[x, y]
        if overlap is None:
            return False

        i, j = overlap
        changed = False
        remove = set()

        for wx in self.domains[x]:
            ok = False
            for wy in self.domains[y]:
                if wx[i] == wy[j]:
                    ok = True
                    break
            if not ok:
                remove.add(wx)

        if remove:
            self.domains[x] -= remove
            changed = True

        return changed

    def ac3(self, arcs=None):
        """
        Enforce arc consistency across all arcs (or a supplied subset).
        Return False if any domain is emptied.
        """
        if arcs is None:
            queue = []
            for x in self.crossword.variables:
                for y in self.crossword.neighbors(x):
                    queue.append((x, y))
        else:
            queue = list(arcs)

        while queue:
            x, y = queue.pop(0)
            if self.revise(x, y):
                if len(self.domains[x]) == 0:
                    return False
                for z in self.crossword.neighbors(x):
                    if z != y:
                        queue.append((z, x))

        return True

    def assignment_complete(self, assignment):
        """
        Return True if every variable has an assigned word.
        """
        for var in self.crossword.variables:
            if var not in assignment:
                return False
        return True

    def consistent(self, assignment):
        """
        Check if assignment has correct lengths, unique words, and no conflicts.
        """
        words = list(assignment.values())
        if len(set(words)) != len(words):
            return False

        for var, word in assignment.items():
            if len(word) != var.length:
                return False

        for var in assignment:
            for neigh in self.crossword.neighbors(var):
                if neigh in assignment:
                    overlap = self.crossword.overlaps[var, neigh]
                    if overlap is None:
                        continue
                    i, j = overlap
                    if assignment[var][i] != assignment[neigh][j]:
                        return False

        return True

    def order_domain_values(self, var, assignment):
        """
        Order domain values by how many options they eliminate for neighbors.
        """
        def conflicts(value):
            total = 0
            for neigh in self.crossword.neighbors(var):
                if neigh in assignment:
                    continue
                overlap = self.crossword.overlaps[var, neigh]
                if overlap is None:
                    continue
                i, j = overlap
                # for w in self.domains[neigh]:
                #     if w == value:
                #         total += 1
                #     elif value[i] != w[j]:
                #         total += 1
                for w in self.domains[neigh]:
                    if value[i] != w[j]:
                        total += 1
            return total

        return sorted(list(self.domains[var]), key=conflicts)

    def select_unassigned_variable(self, assignment):
        """
        Pick an unassigned variable, preferring fewest remaining values
        then highest degree as a tiebreaker.
        """
       
        unassigned = [v for v in self.crossword.variables if v not in assignment]
        unassigned.sort(key=lambda v: (len(self.domains[v]), -len(self.crossword.neighbors(v))))
        return unassigned[0]

    def backtrack(self, assignment):
        """
        Perform backtracking search to extend a partial assignment.
        Return a complete assignment or None if unsolvable.
        """
        if self.assignment_complete(assignment):
            return assignment

        var = self.select_unassigned_variable(assignment)

        for value in self.order_domain_values(var, assignment):
            new_assignment = assignment.copy()
            new_assignment[var] = value

            if self.consistent(new_assignment):
                saved = copy.deepcopy(self.domains)

                self.domains[var] = {value}
                arcs = [(n, var) for n in self.crossword.neighbors(var)]
                if self.ac3(arcs=arcs):
                    result = self.backtrack(new_assignment)
                    if result is not None:
                        return result

                self.domains = saved

        return None


def main():

    # Check usage
    if len(sys.argv) not in [3, 4]:
        sys.exit("Usage: python generate.py structure words [output]")

    # Parse command-line arguments
    structure = sys.argv[1]
    words = sys.argv[2]
    output = sys.argv[3] if len(sys.argv) == 4 else None

    # Generate crossword
    crossword = Crossword(structure, words)
    creator = CrosswordCreator(crossword)
    assignment = creator.solve()

    # Print result
    if assignment is None:
        print("No solution.")
    else:
        creator.print(assignment)
        if output:
            creator.save(assignment, output)


if __name__ == "__main__":
    main()
