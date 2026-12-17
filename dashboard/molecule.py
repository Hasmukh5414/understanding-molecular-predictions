"""2D structure drawings, made locally with RDKit: plain (Task 1) and coloured by an explanation (Task 2)."""

from functools import lru_cache

from rdkit import Chem
from rdkit.Chem.Draw import rdMolDraw2D


@lru_cache(maxsize=512)
def structure_svg(smiles: str, width: int = 360, height: int = 260) -> str:
    molecule = Chem.MolFromSmiles(smiles)
    drawer = rdMolDraw2D.MolDraw2DSVG(width, height)
    options = drawer.drawOptions()
    options.clearBackground = False
    options.addStereoAnnotation = False
    drawer.DrawMolecule(molecule)
    drawer.FinishDrawing()
    return drawer.GetDrawingText()


def _mix(start: tuple, end: tuple, t: float) -> tuple:
    t = min(1.0, max(0.0, t))
    return tuple(a + (b - a) * t for a, b in zip(start, end))


_NEUTRAL = (0.94, 0.94, 0.94)
_BLUE = (0.145, 0.490, 0.878)  # #257de0: raises predicted log S / high importance
_RED = (0.925, 0.275, 0.278)  # #ec4647: lowers predicted log S


@lru_cache(maxsize=512)
def explanation_svg(smiles: str, atom_values: tuple | None = None, signed: bool = False,
                    bond_values: tuple | None = None, width: int = 420, height: int = 320) -> str:
    """Structure with atoms coloured by importance (signed: blue raises, red lowers the predicted log S) and,
    optionally, bonds coloured by their mask value. Atom numbers (1-based) match the charts."""
    molecule = Chem.MolFromSmiles(smiles)
    drawer = rdMolDraw2D.MolDraw2DSVG(width, height)
    options = drawer.drawOptions()
    options.clearBackground = False
    options.addStereoAnnotation = False
    options.annotationFontScale = 0.6
    for atom in molecule.GetAtoms():
        atom.SetProp("atomNote", str(atom.GetIdx() + 1))
    atoms, atom_colours, radii = [], {}, {}
    if atom_values is not None:
        for i, value in enumerate(atom_values):
            target = _BLUE if (not signed or value >= 0) else _RED
            atoms.append(i)
            atom_colours[i] = _mix(_NEUTRAL, target, abs(value))
            radii[i] = 0.3 + 0.25 * min(1.0, abs(value))
    bonds, bond_colours = [], {}
    if bond_values is not None:
        for (a, b), value in bond_values:
            bond = molecule.GetBondBetweenAtoms(int(a), int(b))
            bonds.append(bond.GetIdx())
            bond_colours[bond.GetIdx()] = _mix(_NEUTRAL, _BLUE, value)
    drawer.DrawMolecule(molecule, highlightAtoms=atoms, highlightAtomColors=atom_colours, highlightAtomRadii=radii,
                        highlightBonds=bonds, highlightBondColors=bond_colours)
    drawer.FinishDrawing()
    return drawer.GetDrawingText()
