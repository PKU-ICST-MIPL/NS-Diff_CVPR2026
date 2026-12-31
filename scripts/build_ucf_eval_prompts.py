import argparse
import re
from collections import Counter
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser(description="Build a UCF test-split prompt list for FVD evaluation.")
    parser.add_argument("--input", default=None, help="optional source prompt file. If omitted, prompts are built from UCF class names")
    parser.add_argument("--class-ind", default="/data1/dengzijun/UCF-101/ucfTrainTestlist/classInd.txt")
    parser.add_argument("--test-list", default="/data1/dengzijun/UCF-101/ucfTrainTestlist/testlist01.txt")
    parser.add_argument("--output", default="ucf_2048.txt", help="output prompt file")
    parser.add_argument("--num-prompts", type=int, default=2048, help="number of prompts to write")
    parser.add_argument(
        "--sampling",
        choices=["balanced", "test_distribution"],
        default="balanced",
        help="balanced gives each test class nearly equal prompts; test_distribution follows the official test video counts",
    )
    parser.add_argument("--template", default=None, help="optional prompt template used for UCF class names")
    return parser.parse_args()


def camel_to_words(name):
    special = {"YoYo": "yo-yo", "Skijet": "jet skiing"}
    if name in special:
        return special[name]
    text = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", name)
    text = text.replace("Handstand Pushups", "handstand push-ups")
    text = text.replace("Pull Ups", "pull-ups")
    text = text.replace("Push Ups", "push-ups")
    return text.lower()


PROMPT_BANK = {
    "ApplyEyeMakeup": "A woman carefully applies eye makeup in front of a mirror, keeping her hand steady near her eyelid.",
    "ApplyLipstick": "A person applies lipstick while looking into a vanity mirror, smoothing the color across their lips.",
    "Archery": "An archer draws a bowstring, aims at a distant target, and releases the arrow with controlled form.",
    "BabyCrawling": "A baby crawls across a soft play mat, moving forward on hands and knees toward a toy.",
    "BalanceBeam": "A gymnast performs a balance beam routine with careful steps, turns, and a clean landing.",
    "BandMarching": "A marching band moves down a street in formation while musicians play brass and percussion instruments.",
    "BaseballPitch": "A baseball pitcher winds up on the mound and throws a fast pitch toward home plate.",
    "Basketball": "A basketball player dribbles across the court, changes direction, and passes around a defender.",
    "BasketballDunk": "A player jumps toward the hoop and slams the basketball through the rim with both hands.",
    "BenchPress": "An athlete lies on a bench and presses a loaded barbell upward while a spotter stands nearby.",
    "Biking": "A cyclist rides along an outdoor path, pedaling steadily while the wheels roll over the ground.",
    "Billiards": "A pool player leans over the table, aims the cue stick, and strikes the cue ball into position.",
    "BlowDryHair": "A hairstylist blow-dries long hair with a round brush, lifting the strands for volume.",
    "BlowingCandles": "A child leans toward a birthday cake and blows out the candles as the flames flicker away.",
    "BodyWeightSquats": "A person performs bodyweight squats, lowering their hips and standing back up with steady posture.",
    "Bowling": "A bowler swings the ball forward and releases it down the polished lane toward the pins.",
    "BoxingPunchingBag": "A boxer throws quick punches at a heavy bag, making it swing with each impact.",
    "BoxingSpeedBag": "A boxer rhythmically hits a speed bag as it rebounds rapidly from the platform.",
    "BreastStroke": "A swimmer performs breaststroke in a pool, sweeping the arms outward and kicking through the water.",
    "BrushingTeeth": "A person brushes their teeth at a bathroom sink, moving the toothbrush in short repeated strokes.",
    "CleanAndJerk": "A weightlifter lifts a barbell from the floor to the shoulders and then drives it overhead.",
    "CliffDiving": "A diver leaps from a rocky cliff and drops toward the water with arms extended.",
    "CricketBowling": "A cricket bowler runs up to the crease and delivers the ball with a full arm rotation.",
    "CricketShot": "A cricket batter swings the bat and sends the ball across the field after contact.",
    "CuttingInKitchen": "A cook chops vegetables on a kitchen cutting board with a steady knife motion.",
    "Diving": "A diver springs from a board, rotates through the air, and enters the water cleanly.",
    "Drumming": "A drummer plays a drum kit, striking the snare, toms, and cymbals in a fast rhythm.",
    "Fencing": "Two fencers face each other on a strip, lunging and parrying with quick blade movements.",
    "FieldHockeyPenalty": "A field hockey player takes a penalty shot, pushing the ball toward the goal with the stick.",
    "FloorGymnastics": "A gymnast performs a floor routine with tumbling passes, spins, and controlled landings.",
    "FrisbeeCatch": "A player runs across a field and catches a flying frisbee with outstretched hands.",
    "FrontCrawl": "A swimmer moves through the pool using front crawl, alternating arm strokes and flutter kicks.",
    "GolfSwing": "A golfer rotates through a full swing and strikes the ball from the tee.",
    "Haircut": "A barber trims a customer's hair with scissors and a comb, shaping the sides and top.",
    "Hammering": "A person repeatedly swings a hammer to drive a nail into a piece of wood.",
    "HammerThrow": "An athlete spins in a circle and releases the hammer into the throwing field.",
    "HandstandPushups": "An athlete balances upside down against a wall and performs handstand push-ups.",
    "HandstandWalking": "A gymnast walks forward on their hands, keeping their legs raised and balanced overhead.",
    "HeadMassage": "A person gives a head massage, pressing and rubbing the scalp with both hands.",
    "HighJump": "A high jumper sprints toward the bar, jumps backward, and clears it onto the landing mat.",
    "HorseRace": "Racehorses gallop around a track as jockeys lean forward in their saddles.",
    "HorseRiding": "A rider guides a horse across an arena, moving with the horse's steady gait.",
    "HulaHoop": "A person keeps a hula hoop spinning around their waist with rhythmic hip movements.",
    "IceDancing": "Two ice dancers glide across the rink, turning and lifting in synchronized motion.",
    "JavelinThrow": "An athlete runs forward and throws a javelin high into the field.",
    "JugglingBalls": "A performer juggles several balls in the air, catching and tossing them in a smooth pattern.",
    "JumpingJack": "A person performs jumping jacks, spreading arms and legs outward and bringing them back together.",
    "JumpRope": "An athlete jumps repeatedly over a spinning rope, keeping a quick steady rhythm.",
    "Kayaking": "A kayaker paddles through the water, dipping the paddle on alternating sides of the boat.",
    "Knitting": "A person knits yarn with two needles, looping stitches into a growing piece of fabric.",
    "LongJump": "A long jumper sprints down the runway, leaps from the board, and lands in the sand pit.",
    "Lunges": "An athlete performs lunges, stepping forward and lowering one knee toward the floor.",
    "MilitaryParade": "Soldiers march in formation during a military parade, stepping in unison down the road.",
    "Mixing": "A cook stirs ingredients in a bowl, rotating the spoon through the mixture.",
    "MoppingFloor": "A person mops a floor, pushing the mop back and forth across the surface.",
    "Nunchucks": "A martial artist swings nunchucks through fast circular patterns while controlling each strike.",
    "ParallelBars": "A gymnast performs on parallel bars, swinging and supporting their body above the rails.",
    "PizzaTossing": "A chef tosses pizza dough into the air and catches it while shaping it into a round crust.",
    "PlayingCello": "A musician plays the cello, drawing the bow across the strings while seated.",
    "PlayingDaf": "A musician plays a daf drum, striking and shaking the frame drum with both hands.",
    "PlayingDhol": "A drummer plays a dhol, hitting both sides of the large drum with sticks.",
    "PlayingFlute": "A flutist plays the flute, holding the instrument sideways and moving their fingers over the keys.",
    "PlayingGuitar": "A guitarist strums and picks the strings while holding the instrument across their body.",
    "PlayingPiano": "A pianist plays a melody, moving both hands across the keyboard.",
    "PlayingSitar": "A musician plays a sitar, plucking the strings while seated with the instrument angled upward.",
    "PlayingTabla": "A musician plays tabla drums, tapping complex rhythms with fingers and palms.",
    "PlayingViolin": "A violinist draws the bow across the strings while fingering notes on the neck.",
    "PoleVault": "A pole vaulter plants the pole, bends it into the runway box, and clears the high bar.",
    "PommelHorse": "A gymnast circles their legs around the pommel horse while supporting their body with both hands.",
    "PullUps": "An athlete performs pull-ups, lifting their chin above the bar and lowering under control.",
    "Punch": "A fighter throws a straight punch forward, extending the arm quickly toward the target.",
    "PushUps": "A person performs push-ups on the floor, lowering the chest and pressing back up.",
    "Rafting": "A group paddles an inflatable raft through moving water while waves splash around them.",
    "RockClimbingIndoor": "A climber ascends an indoor climbing wall, gripping colorful holds with hands and feet.",
    "RopeClimbing": "An athlete climbs a vertical rope using arms and legs to pull upward.",
    "Rowing": "Rowers move a boat across the water, pulling their oars in synchronized strokes.",
    "SalsaSpin": "A salsa dancer spins smoothly while their partner guides the turn with one hand.",
    "ShavingBeard": "A man shaves his beard with a razor, carefully scraping foam from his face.",
    "Shotput": "An athlete pushes a heavy shot from the shoulder and sends it into the field.",
    "SkateBoarding": "A skateboarder rides along pavement and performs a trick while balancing on the board.",
    "Skiing": "A skier descends a snowy slope, carving turns with poles and skis.",
    "Skijet": "A rider drives a jet ski across the water, leaning into a turn as spray rises behind.",
    "SkyDiving": "A skydiver freefalls through the air with arms spread before opening the parachute.",
    "SoccerJuggling": "A soccer player juggles the ball with feet, knees, and head without letting it fall.",
    "SoccerPenalty": "A soccer player takes a penalty kick and shoots the ball toward the goal.",
    "StillRings": "A gymnast holds a strength position on still rings, keeping the body steady in the air.",
    "SumoWrestling": "Two sumo wrestlers collide in the ring and push against each other with powerful steps.",
    "Surfing": "A surfer rides along the face of a wave, shifting weight to carve across the water.",
    "Swing": "A child rides a playground swing, moving back and forth as the seat rises and falls.",
    "TableTennisShot": "A table tennis player returns a fast shot across the table with a quick paddle swing.",
    "TaiChi": "A person practices tai chi in a park, moving slowly through flowing poses.",
    "TennisSwing": "A tennis player swings the racket and hits the ball across the court.",
    "ThrowDiscus": "A discus thrower spins inside the circle and releases the disc into the field.",
    "TrampolineJumping": "A gymnast bounces on a trampoline and performs a flip before landing on the mat.",
    "Typing": "A person types quickly on a keyboard, pressing keys in rapid repeated motions.",
    "UnevenBars": "A gymnast swings between uneven bars and releases into a controlled transition.",
    "VolleyballSpiking": "A volleyball player jumps near the net and spikes the ball downward over the blockers.",
    "WalkingWithDog": "A person walks a dog through a park while the dog trots beside them on a leash.",
    "WallPushups": "A person performs wall push-ups, bending the elbows and pressing away from the wall.",
    "WritingOnBoard": "A teacher writes words and diagrams on a board with chalk or marker.",
    "YoYo": "A performer plays with a yo-yo, sending it down the string and snapping it back to the hand.",
}


def load_class_names(class_ind_path, test_list_path):
    class_order = []
    with open(class_ind_path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 2:
                class_order.append(parts[1])
    if not class_order:
        raise RuntimeError(f"No UCF classes found in {class_ind_path}")

    test_counts = Counter()
    with open(test_list_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                test_counts[line.split("/", 1)[0]] += 1
    test_classes = [name for name in class_order if test_counts[name] > 0]
    if not test_classes:
        raise RuntimeError(f"No UCF test classes found in {test_list_path}")
    return test_classes, test_counts


def build_balanced_prompts(classes, num_prompts, template):
    prompts = []
    for idx in range(num_prompts):
        class_name = classes[idx % len(classes)]
        action = camel_to_words(class_name)
        if template:
            prompts.append(template.format(action=action, class_name=class_name))
        else:
            prompts.append(PROMPT_BANK.get(class_name, f"A person performs {action} in a clear action scene."))
    return prompts


def build_test_distribution_prompts(classes, test_counts, num_prompts, template):
    total = sum(test_counts[name] for name in classes)
    quotas = []
    carry = 0.0
    for name in classes:
        exact = num_prompts * test_counts[name] / total
        count = int(exact)
        carry += exact - count
        if carry >= 1.0:
            count += 1
            carry -= 1.0
        quotas.append((name, count))
    while sum(count for _, count in quotas) < num_prompts:
        name, count = max(quotas, key=lambda item: test_counts[item[0]] - item[1])
        quotas[quotas.index((name, count))] = (name, count + 1)
    prompts = []
    for name, count in quotas:
        action = camel_to_words(name)
        if template:
            prompt = template.format(action=action, class_name=name)
        else:
            prompt = PROMPT_BANK.get(name, f"A person performs {action} in a clear action scene.")
        prompts.extend([prompt] * count)
    return prompts[:num_prompts]


def main():
    args = parse_args()
    if args.input:
        with open(args.input, "r", encoding="utf-8") as f:
            source_prompts = [line.strip() for line in f if line.strip()]
        if not source_prompts:
            raise RuntimeError(f"No prompts found in {args.input}")
        prompts = [source_prompts[idx % len(source_prompts)] for idx in range(args.num_prompts)]
        source_desc = f"{len(source_prompts)} source prompts"
    else:
        classes, test_counts = load_class_names(args.class_ind, args.test_list)
        if args.sampling == "balanced":
            prompts = build_balanced_prompts(classes, args.num_prompts, args.template)
        else:
            prompts = build_test_distribution_prompts(classes, test_counts, args.num_prompts, args.template)
        source_desc = f"{len(classes)} official test-split classes"

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        for prompt in prompts:
            f.write(prompt + "\n")
    print(f"Wrote {len(prompts)} prompts to {args.output} from {source_desc} using {args.sampling} sampling.")


if __name__ == "__main__":
    main()
