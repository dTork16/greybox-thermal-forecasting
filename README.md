# When does physics help? Grey-box vs black-box temperature forecasting

You often hear that building physics into a model makes it more accurate and
means you need less data to train it. I wanted to check whether that holds
up, and if it does, when.

The test case is forecasting the indoor temperature of a heated building 24
hours ahead. I fit three models. They all see the same inputs and the same
training data. The only thing that changes is how much structure I force on
them.

The short answer is that physics didn't make the forecasts more accurate. It
made them harder to break. Those turned out to be two different things.

The whole thing runs in about 3 seconds.

## The question

Two claims usually get made for physics-based models, and they get made
together even though they're separate. One is that they're more accurate.
The other is that they need less data. I wanted to test both on the same
problem rather than take either on faith.

So the question is:

> When does forcing a physical model onto a forecast actually help, and when
> is it just getting in the way?

I compare the three models on accuracy, on how much training data they need,
and on what happens when the weather stops looking like the weather they were
trained on.

## Data

The data is simulated. There's nothing to download. `src/simulate.py` makes
it all, so you can clone this and run it with no network connection.

I went back and forth on this. Using a real building's data would be more
convincing in some ways, but it wouldn't let me answer the question. I needed
to know the true system exactly so I could measure how wrong each model was,
and I needed to be able to make the climate colder on demand to see what
happens when conditions shift. You can't do either with a measured dataset.
The price is that none of this tells you whether these models describe a real
building well. That's a real limitation and I've listed it at the bottom.

The generator is a two-capacitance thermal network. One heat store for the
indoor air, one for the walls and floor. The walls soak up heat and give it
back slowly, which is why real buildings lag behind the weather instead of
tracking it. Heating runs on a weekday office schedule. Sunlight comes and
goes, and some days are cloudy. I add sensor noise to what the models get to
see.

![data](figures/01_data.png)

## Methodology

| model | what structure it has |
|---|---|
| Black box | none. Ridge regression on recent temperatures and the weather |
| Grey box | a one-capacitance energy balance with three parameters fit from data |
| Hybrid | the energy balance, plus a learned correction on what it gets wrong |

One thing worth pointing out. The generator uses two heat stores and the grey
box only uses one. That's on purpose. If I fit the same model I used to make
the data, the physics would look great and I'd have learned nothing, because
in real life your model is always simpler than the thing you're modelling.

### How I evaluated it

I split the data by time, not at random. This matters more than it sounds
like it does. Indoor temperature barely moves from one hour to the next, so a
random split would put 1pm in the training set and 2pm in the test set, and
every model would look brilliant for a reason that has nothing to do with
forecasting.

Forecasts run closed-loop. Each model gets the true temperature once at the
start, then has to run on its own predictions for the next 24 hours. I do let
it know the future weather and the heating schedule, since in practice you'd
have a forecast and a timetable.

## Results

The fitted energy balance came out at C = 2.94 kWh/K, R = 4.99 K/kW,
g = 0.34 kW. Those are sensible numbers for a small office, which is a decent
sign the fit isn't nonsense.

### What happens when the weather changes

I trained everything on 30 days averaging 14 °C outside, then tested on a
stretch that was 9 °C colder.

| model | 1 h | 24 h, same weather | 24 h, colder | how much worse |
|---|---|---|---|---|
| Black box | **0.92** | **1.34** | 8.30 | 6.2x |
| Grey box | 2.10 | 3.39 | **3.81** | **1.1x** |
| Hybrid | 2.01 | 1.84 | 5.35 | 2.9x |

RMSE in °C, lower is better.

The black box is the best model right up until the weather changes, and then
it's the worst by a mile. Its error goes up more than six times over. The grey
box hardly reacts at all, going from 3.39 to 3.81, which is about 12%. That's
because an energy balance is tied to the conditions driving it. It can't
wander far from them no matter what the weather does, and that's the whole
point of having it.

![extrapolation](figures/02_extrapolation.png)

### The data efficiency claim didn't hold up

This is the part I expected to go the other way. The usual argument for
grey-box models is that they have fewer parameters so they need less data. I
tested it and got nothing.

| days of training data | Black box | Grey box | Hybrid |
|---|---|---|---|
| 1 | 2.76 | 5.44 | 3.91 |
| 3 | 1.51 | 4.89 | 3.99 |
| 7 | 1.34 | 3.33 | 1.90 |
| 30 | 1.34 | 3.39 | 1.84 |

The black box wins everywhere, including on a single day of data. Thinking
about why, I don't think it's surprising. This system is close to linear, so a
linear model on recent history is already almost the right shape. It has seven
parameters against the grey box's three, but it isn't fighting a structural
error the way the one-capacitance model is. Fewer parameters only helps if the
ones you have are pointed in the right direction.

So the advantage here isn't data efficiency. It's extrapolation.

![summary](figures/03_summary.png)

## Conclusions

Structure buys you robustness, not accuracy.

If you're going to be running under conditions like the ones you trained on,
a flexible model with no physics in it is hard to beat and a lot less work.
The reason to put physics in is that it limits how badly wrong you can go when
things move outside what you've seen, and that's usually when you actually
care about the forecast.

Three things I'd take away:

1. On its home turf the black box won at every horizon and every training
   size I tried, right down to a single day.
2. Shift the climate by 9 degrees and that flips completely. The black box
   gets 6.2 times worse. The grey box gets 1.1 times worse.
3. The hybrid didn't beat both, which I'd half expected it to. It lands
   between them. Its learned correction picks up the same dependence on the
   training weather that the black box has, so it helps when conditions are
   familiar and hurts when they aren't.

The practical version: pick your model based on whether you'll be running it
in conditions like the ones you trained it on, not on which one sounds more
sophisticated.

## What's in here

```
src/simulate.py   makes the data: building, weather, heating schedule
src/models.py     the three models
src/evaluate.py   time-based splitting and closed-loop forecasting
run.py            runs everything and writes the figures
tests/            14 tests
```

## Running it

```bash
pip install -r requirements.txt
python -m pytest tests/ -v
python run.py
```

Everything's seeded so you should get the same numbers I did.

## Limitations

The data is simulated, so this tells you how these models behave, not how
well any of them describes a real building. It's one building, one heating
schedule, one climate shift. The learned parts are all linear, and a
nonlinear correction might close some of the hybrid's gap. I treat the true
building's properties as fixed when in reality you wouldn't know them. And
every number here is a single point estimate with no error bars on it.

## One bug worth mentioning

My first version of the hybrid gave results identical to the black box down
to three decimal places. That was too clean to be real. The problem was that
I'd given the correction term the same inputs as the black box, including the
current indoor temperature, so it could just relearn the entire thing and the
physics was doing nothing. I cut it back to only the outside drivers, weather
and sun and heating and time of day. There's a test in `tests/test_all.py`
that checks the indoor temperature can't leak back in.
