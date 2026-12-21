import {useState} from 'react';
import {Bar, BarChart, CartesianGrid, Cell, ResponsiveContainer, Tooltip, XAxis, YAxis} from 'recharts';
import './App.css';
import results from './results.json';

type Bin = {
  bin: string;
  n: number;
  failures: number;
  predicted: number;
  failedFraction: number;
  gap: number;
  reading: string;
  rough: boolean;
};

type StopRow = {
  threshold: number;
  stops: number;
  realFailures: number;
  falseStops: number;
  missedFailures: number;
};

type ModelBlock = {
  score: number;
  averageGap: number;
  direction: string;
  meanPredicted: number;
  failureFraction: number;
  failures: number;
  runs: number;
  bins: Bin[];
  thresholds: StopRow[];
};

type SplitBlock = {
  label: string;
  runs: number;
  failures: number;
  modelAAboveHalf: number;
  A: ModelBlock;
  B: ModelBlock;
};

type Scale = {
  mean: number;
  sd: number;
};

type MachineType = 'H' | 'M' | 'L';

type ChartBinRow = {
  label: string;
  bin: string;
  n: number;
  failures: number;
  predicted: number;
  failed: number;
  reading: string;
};

const data = results as {
  validation: SplitBlock;
  lockedTest: SplitBlock;
  parameters: {A: Record<string, number>; B: Record<string, number>};
  standardization: {
    temp_diff: Scale;
    power: Scale;
    wear_torque: Scale;
  };
  limits: {
    rnfRuns: number;
    rnfAndFailure: number;
    lowPowerFailures: number;
    lowPowerMeanPredictedA: number;
    highPowerFailures: number;
    highPowerMeanPredictedA: number;
  };
  powerSquareValidation: {
    score: number;
    averageGap: number;
    meanPredicted: number;
    power: number;
    powerSquare: number;
    lowPowerFailures: number;
    lowPowerMeanPredicted: number;
    highPowerFailures: number;
    highPowerMeanPredicted: number;
    linearLowPowerMeanPredicted: number;
    linearHighPowerMeanPredicted: number;
  };
};

function sigmoid(z: number): number {
  return 1 / (1 + Math.exp(-z));
}

function percent(x: number): string {
  return `${(x * 100).toFixed(1)}%`;
}

function baseRate(x: number): string {
  return `${(x * 100).toFixed(2)}%`;
}

function formatCount(n: number): string {
  return n.toLocaleString('en-US');
}

function zUnits(value: number, scale: Scale): number {
  return (value - scale.mean) / scale.sd;
}

function failureLogOdds(
  params: Record<string, number>,
  zTemp: number,
  zPower: number,
  zWear: number,
  machineType: MachineType,
): number {
  return (
    params.intercept +
    zTemp * params.temp_diff +
    zPower * params.power +
    zWear * params.wear_torque +
    (machineType === 'L' ? params.type_L : 0) +
    (machineType === 'M' ? params.type_M : 0)
  );
}

function formatSensor(value: number, mean: number, sliderDigits: number): string {
  if (Math.abs(value - mean) < 1e-6) {
    return mean.toFixed(4);
  }
  return value.toFixed(sliderDigits);
}

function snapToStep(value: number, min: number, max: number, step: number): number {
  const steps = Math.round((value - min) / step);
  const snapped = Math.min(max, Math.max(min, min + steps * step));
  const places = step >= 1 ? 0 : 1;
  return Number(snapped.toFixed(places));
}

function stepFromKey(key: string, value: number, min: number, max: number, step: number): number | null {
  if (key !== 'ArrowLeft' && key !== 'ArrowRight' && key !== 'ArrowUp' && key !== 'ArrowDown') {
    return null;
  }
  const direction = key === 'ArrowLeft' || key === 'ArrowDown' ? -1 : 1;
  return snapToStep(value + direction * step, min, max, step);
}

function findStop(rows: StopRow[], threshold: number): StopRow {
  const key = Math.round(threshold * 100) / 100;
  return rows.find(row => row.threshold === key) ?? rows[0];
}

function findBin(bins: Bin[], name: string): Bin | undefined {
  return bins.find(bin => bin.bin === name);
}

function TryRun({threshold}: {threshold: number}) {
  const scales = data.standardization;
  const [tempDiff, setTempDiff] = useState(scales.temp_diff.mean);
  const [power, setPower] = useState(scales.power.mean);
  const [wearTorque, setWearTorque] = useState(scales.wear_torque.mean);
  const [machineType, setMachineType] = useState<MachineType>('H');
  const zTemp = zUnits(tempDiff, scales.temp_diff);
  const zPower = zUnits(power, scales.power);
  const zWear = zUnits(wearTorque, scales.wear_torque);
  const pA = sigmoid(failureLogOdds(data.parameters.A, zTemp, zPower, zWear, machineType));
  const pB = sigmoid(failureLogOdds(data.parameters.B, zTemp, zPower, zWear, machineType));
  const line = threshold.toFixed(2);

  function resetToTrainingAverage() {
    setTempDiff(scales.temp_diff.mean);
    setPower(scales.power.mean);
    setWearTorque(scales.wear_torque.mean);
    setMachineType('H');
  }

  return (
    <section className="try-run" aria-labelledby="try-run-heading">
      <h2 id="try-run-heading">Try a hypothetical machine run (frozen parameters)</h2>
      <p>
        Computes failure probabilities for custom sensor inputs using frozen training parameters and standardization. Does not refit either model or touch the locked test set.
      </p>
      <div className="try-control">
        <label htmlFor="temp-gap">
          Temperature gap [K]: <strong>{formatSensor(tempDiff, scales.temp_diff.mean, 1)} K</strong> ({zTemp.toFixed(2)} training SD)
        </label>
        <input
          id="temp-gap"
          type="range"
          min={7.5}
          max={12.5}
          step="any"
          value={tempDiff}
          onChange={event => setTempDiff(snapToStep(Number(event.target.value), 7.5, 12.5, 0.1))}
          onKeyDown={event => {
            const next = stepFromKey(event.key, tempDiff, 7.5, 12.5, 0.1);
            if (next === null) {
              return;
            }
            event.preventDefault();
            setTempDiff(next);
          }}
        />
      </div>
      <div className="try-control">
        <label htmlFor="mech-power">
          Mechanical power [W]: <strong>{formatSensor(power, scales.power.mean, 0)} W</strong> ({zPower.toFixed(2)} training SD)
        </label>
        <input
          id="mech-power"
          type="range"
          min={3000}
          max={9500}
          step="any"
          value={power}
          onChange={event => setPower(snapToStep(Number(event.target.value), 3000, 9500, 100))}
          onKeyDown={event => {
            const next = stepFromKey(event.key, power, 3000, 9500, 100);
            if (next === null) {
              return;
            }
            event.preventDefault();
            setPower(next);
          }}
        />
      </div>
      <div className="try-control">
        <label htmlFor="wear-torque">
          Tool wear × torque [min·Nm]: <strong>{formatSensor(wearTorque, scales.wear_torque.mean, 0)}</strong> ({zWear.toFixed(2)} training SD)
        </label>
        <input
          id="wear-torque"
          type="range"
          min={0}
          max={15000}
          step="any"
          value={wearTorque}
          onChange={event => setWearTorque(snapToStep(Number(event.target.value), 0, 15000, 250))}
          onKeyDown={event => {
            const next = stepFromKey(event.key, wearTorque, 0, 15000, 250);
            if (next === null) {
              return;
            }
            event.preventDefault();
            setWearTorque(next);
          }}
        />
      </div>
      <fieldset>
        <legend>Machine type</legend>
        <label>
          <input type="radio" name="machine-type" value="H" checked={machineType === 'H'} onChange={() => setMachineType('H')} /> H (reference)
        </label>
        <label>
          <input type="radio" name="machine-type" value="M" checked={machineType === 'M'} onChange={() => setMachineType('M')} /> M
        </label>
        <label>
          <input type="radio" name="machine-type" value="L" checked={machineType === 'L'} onChange={() => setMachineType('L')} /> L
        </label>
      </fieldset>
      <button type="button" onClick={resetToTrainingAverage}>
        Reset to training average
      </button>
      <div className="table-scroll">
        <table className="stops try-compare">
          <caption>
            Hypothetical reading. “Meets stop threshold” means the prediction reaches the active cutoff ({line}). This simulation does not control physical equipment.
          </caption>
          <thead>
            <tr>
              <th scope="col">Reading</th>
              <th scope="col">Model A</th>
              <th scope="col">Model B</th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <th scope="row">Predicted probability</th>
              <td>{percent(pA)}</td>
              <td>{percent(pB)}</td>
            </tr>
            <tr>
              <th scope="row">Status at {line} threshold</th>
              <td>{pA >= threshold ? 'Meets stop threshold' : 'Below threshold'}</td>
              <td>{pB >= threshold ? 'Meets stop threshold' : 'Below threshold'}</td>
            </tr>
          </tbody>
        </table>
      </div>
      {power < 3500 ? (
        <p className="inline-warning">
          Mechanical power is below 3,500 W. Model A is linear in power, so it underestimates low-power failures.
        </p>
      ) : null}
    </section>
  );
}

function chartLabel(splitName: string, modelName: string, bins: Bin[]): string {
  const bits = bins.map(
    bin =>
      `${bin.bin}, ${bin.n} runs, ${bin.failures} failures, predicted ${bin.predicted.toFixed(2)}, observed ${bin.failedFraction.toFixed(2)}, ${bin.reading}`,
  );
  return `${splitName}. ${modelName}. Predicted probability against the fraction of runs that failed. ${bits.join('. ')}`;
}

function CalibrationTooltip({active, payload}: {active?: boolean; payload?: Array<{payload?: ChartBinRow}>}) {
  if (!active || !payload || payload.length === 0 || !payload[0].payload) {
    return null;
  }
  const row = payload[0].payload;
  return (
    <div className="chart-tooltip">
      <p>
        <strong>
          Bin {row.bin}
        </strong>{' '}
        ({formatCount(row.n)} runs, {row.failures} failed)
      </p>
      <p>Predicted probability: {percent(row.predicted)}</p>
      <p>Observed failure fraction: {percent(row.failed)}</p>
      <p>Wilson check: {row.reading}</p>
    </div>
  );
}

function ReliabilityChart({label, bins}: {label: string; bins: Bin[]}) {
  const rows: ChartBinRow[] = bins.map(bin => ({
    label: `${bin.bin.replace(' to ', '–')} (n=${formatCount(bin.n)})`,
    bin: bin.bin,
    n: bin.n,
    failures: bin.failures,
    predicted: bin.predicted,
    failed: bin.failedFraction,
    reading: bin.reading,
  }));
  const height = Math.max(320, rows.length * 42 + 72);
  return (
    <div>
      <ul className="chart-key">
        <li>
          <span className="swatch swatch-predicted" aria-hidden="true" /> Predicted probability
        </li>
        <li>
          <span className="swatch swatch-observed" aria-hidden="true" /> Fraction that failed
        </li>
      </ul>
      <div className="chart-frame" style={{height}} role="img" aria-label={label}>
        <ResponsiveContainer width="100%" height="100%">
          <BarChart data={rows} layout="vertical" margin={{top: 8, right: 16, bottom: 24, left: 8}}>
            <title>{label}</title>
            <CartesianGrid stroke="#8a8175" />
            <XAxis
              type="number"
              domain={[0, 1]}
              tick={{fill: '#1c1915', fontSize: 16}}
              label={{value: 'probability', position: 'insideBottom', offset: -10, fill: '#1c1915', fontSize: 16}}
            />
            <YAxis type="category" dataKey="label" width={170} tick={{fill: '#1c1915', fontSize: 16}} />
            <Tooltip content={<CalibrationTooltip />} />
            <Bar dataKey="predicted" name="Predicted probability" fill="#0b3a66" />
            <Bar dataKey="failed" name="Fraction that failed" fill="#9a3412" />
          </BarChart>
        </ResponsiveContainer>
      </div>
    </div>
  );
}

function ScoreChart({label, scoreA, scoreB}: {label: string; scoreA: number; scoreB: number}) {
  const rows = [
    {model: 'Model A', score: scoreA},
    {model: 'Model B', score: scoreB},
  ];
  return (
    <div className="chart-frame chart-frame-score" role="img" aria-label={label}>
      <ResponsiveContainer width="100%" height="100%">
        <BarChart data={rows} margin={{top: 8, right: 16, bottom: 24, left: 16}}>
          <title>{label}</title>
          <CartesianGrid stroke="#8a8175" />
          <XAxis dataKey="model" tick={{fill: '#1c1915', fontSize: 16}} />
          <YAxis
            domain={[-500, 0]}
            tick={{fill: '#1c1915', fontSize: 16}}
            label={{value: 'score', angle: -90, position: 'insideLeft', fill: '#1c1915', fontSize: 16}}
          />
          <Tooltip contentStyle={{fontSize: 16, color: '#1c1915'}} />
          <Bar dataKey="score" name="Score (log10 likelihood)">
            <Cell fill="#1f4d3a" />
            <Cell fill="#9a3412" />
          </Bar>
        </BarChart>
      </ResponsiveContainer>
    </div>
  );
}

function StopTable({threshold, modelA, modelB}: {threshold: number; modelA: ModelBlock; modelB: ModelBlock}) {
  const a = findStop(modelA.thresholds, threshold);
  const b = findStop(modelB.thresholds, threshold);
  return (
    <div className="table-scroll">
      <table className="stops">
        <caption>
          Simulated plant stops. A stop is counted when the predicted failure probability is at least {threshold.toFixed(2)}.
        </caption>
        <thead>
          <tr>
            <th scope="col">Count</th>
            <th scope="col">Model A</th>
            <th scope="col">Model B</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <th scope="row">Total stops triggered</th>
            <td>{a.stops}</td>
            <td>{b.stops}</td>
          </tr>
          <tr>
            <th scope="row">Real failures caught</th>
            <td>{a.realFailures}</td>
            <td>{b.realFailures}</td>
          </tr>
          <tr>
            <th scope="row">False stops (machine survived)</th>
            <td>{a.falseStops}</td>
            <td>{b.falseStops}</td>
          </tr>
          <tr>
            <th scope="row">Missed failures (below threshold)</th>
            <td>{a.missedFailures}</td>
            <td>{b.missedFailures}</td>
          </tr>
        </tbody>
      </table>
    </div>
  );
}

function SplitSection({
  id,
  heading,
  subtitle,
  block,
  threshold,
  testSection,
}: {
  id: string;
  heading: string;
  subtitle: string;
  block: SplitBlock;
  threshold: number;
  testSection: boolean;
}) {
  const scoreLabel = `${heading}. log10 likelihood. Model A ${block.A.score.toFixed(2)}. Model B ${block.B.score.toFixed(2)}. Higher, closer to zero, is better.`;
  return (
    <section className={testSection ? 'split split-test' : 'split'} aria-labelledby={id}>
      <h2 id={id}>{heading}</h2>
      <p>{subtitle}</p>
      <p>
        {block.failures} of {formatCount(block.runs)} runs failed ({baseRate(block.A.failureFraction)}). Mean predicted probability: Model A {percent(block.A.meanPredicted)} | Model B {percent(block.B.meanPredicted)}.
      </p>
      <h3>Score, log10 likelihood</h3>
      <p>
        log10 likelihood (closer to 0 is better): Model A {block.A.score.toFixed(2)} | Model B {block.B.score.toFixed(2)}. Calibration (average gap): Model A {block.A.averageGap.toFixed(4)} | Model B {block.B.averageGap.toFixed(4)}.
      </p>
      <figure className="chart-figure">
        <ScoreChart label={scoreLabel} scoreA={block.A.score} scoreB={block.B.score} />
        <figcaption>Score chart for {heading.toLowerCase()} only. The bar closer to zero is the better score.</figcaption>
      </figure>
      <h3>Model A calibration</h3>
      <figure className="chart-figure">
        <ReliabilityChart label={chartLabel(heading, 'Model A', block.A.bins)} bins={block.A.bins} />
        <figcaption>
          Each pair of bars compares predicted probability against the observed failure fraction per bin. The axis shows the run count. A taller predicted bar indicates overconfidence. A taller observed bar indicates underconfidence.
        </figcaption>
      </figure>
      <h3>Model B calibration</h3>
      <figure className="chart-figure">
        <ReliabilityChart label={chartLabel(heading, 'Model B', block.B.bins)} bins={block.B.bins} />
        <figcaption>
          Each pair of bars compares predicted probability against the observed failure fraction per bin. In Model B, predicted bars sit well above observed failure rates across bins.
        </figcaption>
      </figure>
      <h3>Simulated plant stops at {threshold.toFixed(2)}</h3>
      <StopTable threshold={threshold} modelA={block.A} modelB={block.B} />
    </section>
  );
}

export default function App() {
  const [threshold, setThreshold] = useState(0.5);
  const paramsA = data.parameters.A;
  const paramsB = data.parameters.B;
  const limits = data.limits;
  const square = data.powerSquareValidation;
  const lockedA05 = findStop(data.lockedTest.A.thresholds, 0.05);
  const lockedA10 = findStop(data.lockedTest.A.thresholds, 0.1);
  const lockedA15 = findStop(data.lockedTest.A.thresholds, 0.15);
  const lockedA50 = findStop(data.lockedTest.A.thresholds, 0.5);
  const lockedB50 = findStop(data.lockedTest.B.thresholds, 0.5);
  const valA05 = findStop(data.validation.A.thresholds, 0.05);
  const valA10 = findStop(data.validation.A.thresholds, 0.1);
  const valA15 = findStop(data.validation.A.thresholds, 0.15);
  const valB50 = findStop(data.validation.B.thresholds, 0.5);
  const bin30 = findBin(data.lockedTest.A.bins, '0.3 to 0.4');
  const bin40 = findBin(data.lockedTest.A.bins, '0.4 to 0.5');

  return (
    <main className="page">
      <p className="kicker">Probability for AI</p>
      <p className="course-cite">
        Course: <a href="https://pai.stanford.edu/">Probability for AI</a>, Stanford University.
      </p>
      <h1>When can a failure probability stop the line?</h1>
      <p>
        Industrial reliability engineers and AI governance teams need a clear decision rule: when should a model trigger an automatic shutdown, and when should it escalate to a human operator?
      </p>
      <p>
        Each machine run either fails or survives (a Bernoulli trial). Both models estimate failure probability using a logistic model (σ of a weighted sum) built on four inputs. Three are physical stress features, standardized in training standard-deviation units. The fourth is machine type.
      </p>
      <ul className="bullet-list">
        <li>
          <strong>Temperature gap [K]:</strong> process temperature minus air temperature.
        </li>
        <li>
          <strong>Mechanical power [W]:</strong> torque × rotational speed × 2π/60.
        </li>
        <li>
          <strong>Tool wear × torque [min·Nm]:</strong> proxy for mechanical wear under load.
        </li>
        <li>
          <strong>Machine type:</strong> Type L and Type M, measured relative to Type H (reference).
        </li>
      </ul>
      <p>Two training strategies, one evaluation standard.</p>
      <ul className="bullet-list">
        <li>
          <strong>Model A (unweighted):</strong> fits parameters by maximizing ordinary log-likelihood, where every training run carries weight 1.
        </li>
        <li>
          <strong>Model B (class-weighted):</strong> uses weight n / (2 × class count). On this training set that is 15.08 for each failure and 0.52 for each survival, so a failure weighs about 29 times a survival.
        </li>
      </ul>
      <p>
        Both models are evaluated on ordinary log10 likelihood (higher, closer to zero, is better) and calibration, measured by the average gap between predicted risk and observed failure rates.
      </p>
      <p>
        Runs inside a probability bin do not share a single failure chance. Because each run has its own probability, the true failure count follows a Poisson-binomial distribution. The Wilson interval used to label each bin is a binomial approximation of the observed failure fraction, not an exact Poisson-binomial test.
      </p>

      <h2>Scope and dataset limitation</h2>
      <p className="limitation">
        This study uses the synthetic UCI AI4I 2020 Predictive Maintenance Dataset (CC BY 4.0). Results illustrate probability calibration and governance behavior on a controlled benchmark. They are not field-validated failure probabilities or operational justification for stopping live industrial equipment.
      </p>

      <h2>Pre-registered decision from validation</h2>
      <blockquote className="conclusion">
        <p>Written before opening the locked test set.</p>
        <p>Neither model justifies an unconditional automatic line stop at a 0.50 threshold.</p>
        <ul className="bullet-list">
          <li>
            <strong>Do not automate with Model B.</strong> Severe overconfidence (average gap {data.validation.B.averageGap.toFixed(4)}, score {data.validation.B.score.toFixed(2)}) inflates average predicted risk to {percent(data.validation.B.meanPredicted)} against a {baseRate(data.validation.B.failureFraction)} observed failure rate. At average stress it predicts {percent(sigmoid(paramsB.intercept))} for Type H and {percent(sigmoid(paramsB.intercept + paramsB.type_L))} for Type L.
          </li>
          <li>
            <strong>Use Model A for human escalation, not auto-shutdown.</strong> It is well calibrated (average gap {data.validation.A.averageGap.toFixed(4)}, score {data.validation.A.score.toFixed(2)}, average-stress risk of {percent(sigmoid(paramsA.intercept))} for Type H and {percent(sigmoid(paramsA.intercept + paramsA.type_L))} for Type L), and only {data.validation.modelAAboveHalf} validation runs reach 0.50. High-risk predictions sit in a sparse tail and should prompt human inspection rather than an unsupervised stop.
          </li>
        </ul>
      </blockquote>

      <div className="slider-block">
        <label htmlFor="stop-line">
          Trigger a simulated stop when predicted failure probability is at least <strong>{threshold.toFixed(2)}</strong>. Use the arrow keys or drag the slider. Validation and locked test sets are tracked separately.
        </label>
        <input
          id="stop-line"
          type="range"
          min={0.05}
          max={0.95}
          step={0.05}
          value={threshold}
          onChange={event => setThreshold(Math.round(Number(event.target.value) * 100) / 100)}
        />
      </div>

      <TryRun threshold={threshold} />

      <SplitSection
        id="validation-heading"
        heading="Validation"
        subtitle="Used to inspect model fit prior to touching the locked test set."
        block={data.validation}
        threshold={threshold}
        testSection={false}
      />
      <SplitSection
        id="locked-heading"
        heading="Locked test"
        subtitle="Opened once. Parameters and training standardization remained strictly frozen."
        block={data.lockedTest}
        threshold={threshold}
        testSection
      />

      <h2>What the locked test confirms</h2>
      <p>
        Opened once. Parameters and training standardization remained strictly frozen. Model B remains severely miscalibrated (average gap {data.lockedTest.B.averageGap.toFixed(4)}, score {data.lockedTest.B.score.toFixed(2)}), triggering {lockedB50.falseStops} unnecessary stops on healthy machines. Model A stays tightly calibrated (average gap {data.lockedTest.A.averageGap.toFixed(4)}, score {data.lockedTest.A.score.toFixed(2)}), catching {lockedA50.realFailures} of {lockedA50.stops} flagged runs at 0.50 with zero false alarms, while leaving {lockedA50.missedFailures} failures below the cutoff.
      </p>

      <h2>The stop threshold is a cost decision</h2>
      <p>A calibrated model estimates risk. The operational cutoff reflects cost. Keep the two separate.</p>
      <p>
        If an unnecessary stop costs C_stop and a missed failure costs C_miss, the break-even decision threshold is C_stop / (C_stop + C_miss). A 0.05 threshold treats a missed failure as 19 times costlier than a false stop. A 0.10 threshold treats it as 9 times costlier. A 0.15 threshold treats it as roughly 5.7 times costlier. These cutoffs are illustrative policy choices, not learned parameters.
      </p>
      <p>
        At 0.05, Model A catches {lockedA05.realFailures} of {data.lockedTest.failures} failures with {lockedA05.falseStops} false stops. Model B at 0.50 catches {lockedB50.realFailures} of {data.lockedTest.failures} and stops {lockedB50.falseStops} machines that survived. Model B’s 0.50 does not represent a 50% chance of failure. It is an uncalibrated score acting as an implicit cutoff.
      </p>
      <div className="table-scroll">
        <table className="stops">
          <caption>Locked test trade-offs across thresholds. Caught means the stopped run really failed.</caption>
          <thead>
            <tr>
              <th scope="col">Model and line</th>
              <th scope="col">Caught failures</th>
              <th scope="col">False stops</th>
              <th scope="col">Missed failures</th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <th scope="row">Model A at 0.05</th>
              <td>
                {lockedA05.realFailures} of {data.lockedTest.failures}
              </td>
              <td>{lockedA05.falseStops}</td>
              <td>{lockedA05.missedFailures}</td>
            </tr>
            <tr>
              <th scope="row">Model A at 0.10</th>
              <td>
                {lockedA10.realFailures} of {data.lockedTest.failures}
              </td>
              <td>{lockedA10.falseStops}</td>
              <td>{lockedA10.missedFailures}</td>
            </tr>
            <tr>
              <th scope="row">Model A at 0.15</th>
              <td>
                {lockedA15.realFailures} of {data.lockedTest.failures}
              </td>
              <td>{lockedA15.falseStops}</td>
              <td>{lockedA15.missedFailures}</td>
            </tr>
            <tr>
              <th scope="row">Model B at 0.50</th>
              <td>
                {lockedB50.realFailures} of {data.lockedTest.failures}
              </td>
              <td>{lockedB50.falseStops}</td>
              <td>{lockedB50.missedFailures}</td>
            </tr>
          </tbody>
        </table>
      </div>
      <p>
        Validation reference, counted separately: Model A catches {valA05.realFailures} of {data.validation.failures} failures ({valA05.falseStops} false stops) at 0.05, {valA10.realFailures} ({valA10.falseStops} false stops) at 0.10, and {valA15.realFailures} ({valA15.falseStops} false stops) at 0.15. Model B at 0.50 catches {valB50.realFailures} of {data.validation.failures} ({valB50.falseStops} false stops).
      </p>

      <h2>What didn’t work</h2>
      <div className="note">
        <p>
          <strong>Class weighting distorts both the intercept and the other parameters.</strong> Weighting failures by 15.08 and survivals by 0.52 gives ln(15.08 / 0.52) = 3.37. Model B’s intercept sits {(paramsB.intercept - paramsA.intercept).toFixed(2)} log-odds above Model A’s, and the mechanical power parameter drops from {paramsA.power.toFixed(4)} to {paramsB.power.toFixed(4)}. Model B is not Model A shifted upward. Weighting changes the parameters and destroys calibration.
        </p>
        <p>
          <strong>Sparse high-risk tail.</strong> Model A exceeds 0.50 on only {data.validation.modelAAboveHalf} validation runs and {data.lockedTest.modelAAboveHalf} locked-test runs. That is too few events to validate an unsupervised shutdown.
        </p>
        {bin30 && bin40 ? (
          <p>
            <strong>Mid-range underconfidence on the locked test.</strong> Two bins under-predicted observed risk: {bin30.bin} ({bin30.n} runs, mean prediction {bin30.predicted.toFixed(2)}, {bin30.failures} failures) and {bin40.bin} ({bin40.n} runs, mean prediction {bin40.predicted.toFixed(2)}, {bin40.failures} failures).
          </p>
        ) : null}
        <p>
          <strong>Unobservable random failures (RNF).</strong> Random failures cannot be predicted from the three physical stress sensors. The locked test includes {limits.rnfRuns} RNF-flagged runs ({limits.rnfAndFailure} failed). Identifiers and the failure-mode flags TWF, HDF, PWF, OSF, and RNF stay out of the inputs, because those flags leak the label.
        </p>
        <p>
          <strong>Linear power misses low-power failures.</strong> Model A assigns a single positive parameter ({paramsA.power.toFixed(4)}) to standardized mechanical power, so predicted risk rises with power and cannot flag both extremes. On the locked test, {limits.highPowerFailures} failures occurred above 9,000 W (average Model A prediction {limits.highPowerMeanPredictedA.toFixed(2)}) and {limits.lowPowerFailures} occurred below 3,500 W (average prediction {limits.lowPowerMeanPredictedA.toFixed(4)}).
        </p>
        <p>
          <strong>Exploratory validation-only check (quadratic power).</strong> Adding squared standardized power, fit on train and scored on validation, assigns a quadratic parameter of {square.powerSquare.toFixed(4)} and reduces the linear term to {square.power.toFixed(4)}. Validation log10 likelihood moves from {data.validation.A.score.toFixed(2)} to {square.score.toFixed(2)}, with average gap {square.averageGap.toFixed(4)} and mean prediction {square.meanPredicted.toFixed(4)}. Average predicted probability rises from {square.linearLowPowerMeanPredicted.toFixed(4)} to {square.lowPowerMeanPredicted.toFixed(2)} across the {square.lowPowerFailures} validation failures below 3,500 W, and from {square.linearHighPowerMeanPredicted.toFixed(2)} to {square.highPowerMeanPredicted.toFixed(2)} across the {square.highPowerFailures} failures above 9,000 W. A separate script repeats that check from train and validation. It does not read the locked test, and it does not replace Model A.
        </p>
      </div>

      <details className="method-details">
        <summary>Methodology, calibration definitions, and locked-test governance</summary>
        <ul className="bullet-list">
          <li>
            <strong>Split and leakage.</strong> Runs are grouped by UDI, shuffled with seed 42, and cut into 60% train, 20% validation, and 20% locked test. The training mean and standard deviation of each stress are fixed before validation is scored. UDI, Product ID, and the flags TWF, HDF, PWF, OSF, and RNF are not inputs.
          </li>
          <li>
            <strong>Average gap.</strong> Predicted probabilities sit in bins 0.1 wide, from 0 to 1. Empty bins are skipped. A bin’s gap is its mean predicted probability minus its observed failure fraction. The average gap is the run-weighted mean of the absolute bin gaps.
          </li>
          <li>
            <strong>Wilson intervals, z = 1.96.</strong> Near a 3% failure rate, and in a bin with few runs, a symmetric Normal band can fall below 0. The Wilson interval stays inside 0 and 1. It labels the observed fraction in the bin. It is not the average gap, and it is not an exact Poisson-binomial test.
          </li>
          <li>
            <strong>Locked test.</strong> The file is written once and sealed with SHA-256. Opening it checks that hash, checks that the frozen parameters reproduce the saved validation scores within 1e-6, and then marks the seal opened and scored. A second pass is refused. The refusal check runs on a temporary seal, not on the real locked file.
          </li>
        </ul>
      </details>

      <h2>Frozen model parameters</h2>
      <p>
        At training-average stress, Model A is Type H {percent(sigmoid(paramsA.intercept))}, Type M {percent(sigmoid(paramsA.intercept + paramsA.type_M))}, and Type L {percent(sigmoid(paramsA.intercept + paramsA.type_L))}. Model B is Type H {percent(sigmoid(paramsB.intercept))}, Type M {percent(sigmoid(paramsB.intercept + paramsB.type_M))}, and Type L {percent(sigmoid(paramsB.intercept + paramsB.type_L))}. A negative temperature-gap parameter means risk increases as the temperature gap narrows.
      </p>
      <div className="table-scroll">
        <table className="stops">
          <caption>Log-odds parameters. Stress parameters are per training standard deviation. Type H is the reference.</caption>
          <thead>
            <tr>
              <th scope="col">Parameter</th>
              <th scope="col">Model A</th>
              <th scope="col">Model B</th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <th scope="row">Intercept, Type H at average stress</th>
              <td>{paramsA.intercept.toFixed(4)}</td>
              <td>{paramsB.intercept.toFixed(4)}</td>
            </tr>
            <tr>
              <th scope="row">Temperature gap</th>
              <td>{paramsA.temp_diff.toFixed(4)}</td>
              <td>{paramsB.temp_diff.toFixed(4)}</td>
            </tr>
            <tr>
              <th scope="row">Mechanical power</th>
              <td>{paramsA.power.toFixed(4)}</td>
              <td>{paramsB.power.toFixed(4)}</td>
            </tr>
            <tr>
              <th scope="row">Wear × torque</th>
              <td>{paramsA.wear_torque.toFixed(4)}</td>
              <td>{paramsB.wear_torque.toFixed(4)}</td>
            </tr>
            <tr>
              <th scope="row">Type L, versus Type H</th>
              <td>{paramsA.type_L.toFixed(4)}</td>
              <td>{paramsB.type_L.toFixed(4)}</td>
            </tr>
            <tr>
              <th scope="row">Type M, versus Type H</th>
              <td>{paramsA.type_M.toFixed(4)}</td>
              <td>{paramsB.type_M.toFixed(4)}</td>
            </tr>
          </tbody>
        </table>
      </div>

      <p className="footer">
        Data: UCI AI4I 2020 Predictive Maintenance Dataset (CC BY 4.0){' '}
        <a href="https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset">UCI Machine Learning Repository</a>
        . GitHub:{' '}
        <a href="https://github.com/tshapedconsultant">tshapedconsultant</a>
      </p>
    </main>
  );
}
