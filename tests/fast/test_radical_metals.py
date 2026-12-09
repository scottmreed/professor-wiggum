"""The electron inventory counts metals, so metal electron-transfer steps can be checked."""
import pytest

from mechanistic_agent.core.mechanism_moves import parse_mechanism_moves
from mechanistic_agent.core.radical_validation import validate_radical_moves

VALID = [
    # ketyl formation: lithium gives one electron to carbon, the pi pair goes to oxygen
    ("[Li:1].[CH2:2]=[O:3]>>[Li+:1].[CH2:2][O-:3]", "et:1>2;pi:2-3>3"),
    # zinc(I) to zinc(II): the second electron of a two-step reduction
    ("[CH3:1][CH:2][CH3:3].[Zn+:4]>>[CH3:1][CH-:2][CH3:3].[Zn+2:4]", "et:4>2"),
    # sodium, a full-atom donor with a radical count RDKit does assign
    ("[Na:1].[CH3:2][CH:3][CH3:4]>>[Na+:1].[CH3:2][CH-:3][CH3:4]", "et:1>3"),
    # a carbon radical trapped by titanium(III): RDKit gives [Ti] no radical count
    ("[CH3:1][CH:2][CH3:3].[Cl:4][Ti:5]>>[CH3:1][CH:2]([CH3:3])[Ti:5][Cl:4]", "rad:2>5;rad:5>2"),
    # chlorine atom abstraction from titanium by zinc, all three fishhooks drawn
    ("[Cl:1][Ti:2][Cl:3].[Zn:4]>>[Cl:1][Ti:2].[Cl:3][Zn:4]", "rad:4>3;sigma:2-3>4:e1;sigma:3-2>2:e1"),
    # samarium(II) to samarium(III)
    ("[I:1][Sm:2][I:3].[CH3:4][CH:5][CH3:6]>>[I:1][Sm+:2][I:3].[CH3:4][CH-:5][CH3:6]", "et:2>5"),
    # tin radical abstracts bromine (tin was outside the inventory before)
    ("[CH3:1][Sn:2]([CH3:3])[CH3:4].[Br:5][CH3:6]>>[CH3:1][Sn:2]([CH3:3])([CH3:4])[Br:5].[CH3:6]",
     "rad:2>5;sigma:6-5>2:e1;sigma:5-6>6:e1"),
    # a metal may also give a pair: oxidative-addition style lone-pair donation
    ("[Zn:1].[CH3:2][Br:3]>>[Zn+:1][CH3:2].[Br-:3]", "lp:1>2;sigma:2-3>3"),
]


@pytest.mark.parametrize("reaction,notation", VALID)
def test_metal_steps_with_complete_arrows_are_valid(reaction, notation):
    result = validate_radical_moves(reaction, parse_mechanism_moves(notation))
    assert result["valid"], result


INVALID = [
    # one fishhook short: the Ti-Cl bond cannot give one electron and vanish
    ("[Cl:1][Ti:2][Cl:3].[Zn:4]>>[Cl:1][Ti:2].[Cl:3][Zn:4]", "rad:4>3;sigma:3-2>2:e1", "bond electron changes"),
    # zinc(II) has no electron left to give
    ("[CH3:1][CH:2][CH3:3].[Zn+2:4]>>[CH3:1][CH-:2][CH3:3].[Zn+2:4]", "et:4>2", "capacity exceeded"),
    # lithium cannot give a pair
    ("[Li:1].[CH3:2][Br:3]>>[Li:1][CH3:2].[Br-:3]", "lp:1>2;sigma:2-3>3", "capacity exceeded"),
]


@pytest.mark.parametrize("reaction,notation,message", INVALID)
def test_metal_steps_with_wrong_arrows_fail_with_the_real_reason(reaction, notation, message):
    result = validate_radical_moves(reaction, parse_mechanism_moves(notation))
    assert not result["valid"]
    assert message in result["error"], result


def test_an_element_outside_the_inventory_is_named():
    result = validate_radical_moves("[Xe:1].[CH3:2]>>[Xe:1][CH3:2]", parse_mechanism_moves("rad:2>1"))
    assert not result["valid"]
    assert "does not support element Xe" in result["error"]
