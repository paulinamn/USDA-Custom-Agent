import { StateGraph, START, END, Annotation, messagesStateReducer } from "@langchain/langgraph/web";
import { invokeStructuredPrompt, sendTraceMessage } from "@arcgis/ai-components/utils/index.js";
import type { AgentRegistration, ChatHistory } from "@arcgis/ai-components/utils/index.js";
import type { RunnableConfig } from "@langchain/core/runnables";
import z from "zod";
import Chart from "chart.js/auto";
import type { ChartData, ChartOptions, Plugin } from "chart.js";
import FeatureLayer from "@arcgis/core/layers/FeatureLayer.js";
import MapView from "@arcgis/core/views/MapView.js";
import * as geometryEngine from "@arcgis/core/geometry/geometryEngine.js";

const RMA_FEATURE_SERVICE_URL =
  "https://services.arcgis.com/hRUr1F8lE8Jq2uJo/arcgis/rest/services/RMA_Reports/FeatureServer/0";
const STATES_SERVICE_URL =
  "https://services.arcgis.com/P3ePLMYs2RVChkJx/arcgis/rest/services/USA_States_Generalized_Boundaries/FeatureServer/0";

// USDA-aligned colour palette — forest greens, sage, and wheat gold
const BAR_COLOURS = [
  "#2D6A4F",
  "#52B788",
  "#B7A369",
  "#1B4332",
  "#74C69D",
  "#D4A853",
  "#40916C",
  "#95D5B2",
  "#A07C3A",
  "#386641",
  "#6DB33F",
  "#4A7C59",
];

/**
 * --- Types ---
 */
type ClassificationChartContext = {
  mapView: MapView;
};

type ChartPanelOptions = {
  mapView: MapView;
  stateFilter: string;
};

/**
 * --- State ---
 */
const ClassificationChartState = Annotation.Root({
  messages: Annotation<ChatHistory>({
    reducer: messagesStateReducer,
    default: () => [],
  }),
  outputMessage: Annotation<string>({
    reducer: (current = "", update) =>
      typeof update === "string" && update.trim()
        ? current
          ? `${current}\n\n${update}`
          : update
        : current,
    default: () => "",
  }),
  // Optional US state to pre-filter, empty string means no filter
  stateFilter: Annotation<string>({
    reducer: (_current, update) => update ?? "",
    default: () => "",
  }),
});

type ClassificationChartStateType = typeof ClassificationChartState.State;

/**
 * --- Prompt ---
 */
const chartParamsPrompt = String.raw`
You are an assistant helping users visualize USDA RMA fraud report data.

From the user's message, extract:
- "stateFilter": if the user wants to limit the chart to a specific US state, return the full state name (e.g. "Iowa").
  Otherwise return an empty string "" to indicate no filter (show all states).
`;

/**
 * --- Node 1: "extractChartParams" ---
 * Uses LLM to extract an optional state filter from the user message.
 */
const extractChartParams = async (
  state: ClassificationChartStateType,
  config?: RunnableConfig,
): Promise<Partial<ClassificationChartStateType>> => {
  await sendTraceMessage({ text: "Classification Chart Agent: extracting chart parameters" }, config);

  const schema = z.object({
    stateFilter: z.string(),
  });

  const response = await invokeStructuredPrompt({
    promptText: chartParamsPrompt,
    modelTier: "default",
    messages: state.messages,
    schema,
  });

  return { stateFilter: response.stateFilter ?? "" };
};

const PANEL_ID = "chart-311-panel";
const FLASH_TIMINGS_MS = [0, 140, 280, 420];
const layerFlashTimers = new WeakMap<FeatureLayer, number[]>();

const escapeSqlString = (value: string): string => value.replace(/'/g, "''");

const resolveFieldName = (layer: FeatureLayer, candidates: string[]): string | null => {
  for (const name of candidates) {
    if (layer.fields.some((field) => field.name === name)) {
      return name;
    }
  }

  return null;
};

const getOrAddRMALayer = async (mapView: MapView): Promise<FeatureLayer> => {
  const map = mapView.map;
  if (!map) {
    throw new Error("MapView must have a map before filtering RMA reports");
  }

  const existing = map.allLayers.find(
    (layer) => layer.type === "feature" && Boolean((layer as FeatureLayer).url?.includes("RMA_Reports")),
  ) as FeatureLayer | undefined;

  if (existing) {
    if (!existing.loaded) {
      await existing.load();
    }

    return existing;
  }

  const layer = new FeatureLayer({ url: RMA_FEATURE_SERVICE_URL });
  map.add(layer);
  await layer.load();
  return layer;
};

const buildStateWhereClause = async (
  layer: FeatureLayer,
  stateFilter: string,
  config?: RunnableConfig,
): Promise<string | null> => {
  const trimmedStateFilter = stateFilter.trim();
  if (!trimmedStateFilter) {
    return "1=1";
  }

  const stateField = resolveFieldName(layer, ["state", "STATE", "State", "state_name", "STATE_NAME", "ST"]);
  if (stateField) {
    return `${stateField} = '${escapeSqlString(trimmedStateFilter)}'`;
  }

  await sendTraceMessage(
    { text: `Classification Chart Agent: no state field found, deriving ${trimmedStateFilter} reports spatially` },
    config,
  );

  const objectIdField = layer.objectIdField || "OBJECTID";
  const rmaQuery = layer.createQuery();
  rmaQuery.where = "1=1";
  rmaQuery.returnGeometry = true;
  rmaQuery.outFields = [objectIdField];
  rmaQuery.outSpatialReference = { wkid: 4326 };

  const statesLayer = new FeatureLayer({ url: STATES_SERVICE_URL });
  const statesQuery = statesLayer.createQuery();
  statesQuery.where = `STATE_NAME = '${escapeSqlString(trimmedStateFilter)}'`;
  statesQuery.returnGeometry = true;
  statesQuery.outFields = ["STATE_NAME"];
  statesQuery.outSpatialReference = { wkid: 4326 };

  let rmaResult;
  try {
    rmaResult = await layer.queryFeatures(rmaQuery);
  } catch (error) {
    throw new Error(`Unable to query report geometries: ${(error as Error).message}`);
  }

  let statesResult;
  try {
    statesResult = await statesLayer.queryFeatures(statesQuery);
  } catch (error) {
    throw new Error(`Unable to query state boundaries: ${(error as Error).message}`);
  }

  const targetStateGeometry = statesResult.features[0]?.geometry;
  if (!targetStateGeometry) {
    return "1=0";
  }

  const matchingObjectIds = rmaResult.features
    .filter((feature) => {
      try {
        return Boolean(feature.geometry && geometryEngine.contains(targetStateGeometry, feature.geometry));
      } catch {
        return false;
      }
    })
    .map((feature) => Number(feature.attributes[objectIdField]))
    .filter((objectId) => Number.isFinite(objectId));

  return matchingObjectIds.length > 0 ? `${objectIdField} IN (${matchingObjectIds.join(",")})` : "1=0";
};

const flashFilteredReports = async (mapView: MapView, layer: FeatureLayer): Promise<void> => {
  await mapView.whenLayerView(layer);

  const activeTimers = layerFlashTimers.get(layer) ?? [];
  for (const timerId of activeTimers) {
    window.clearTimeout(timerId);
  }

  const baseOpacity = 1;
  layer.opacity = baseOpacity;

  const nextTimers = FLASH_TIMINGS_MS.map((delayMs, index) => window.setTimeout(() => {
    layer.opacity = index % 2 === 0 ? 0.2 : baseOpacity;
  }, delayMs));

  nextTimers.push(window.setTimeout(() => {
    layer.opacity = baseOpacity;
    layerFlashTimers.delete(layer);
  }, FLASH_TIMINGS_MS[FLASH_TIMINGS_MS.length - 1] + 140));

  layerFlashTimers.set(layer, nextTimers);
};

const applyClassificationFilter = async (
  mapView: MapView,
  classifications: string[],
  stateFilter: string,
): Promise<void> => {
  const layer = await getOrAddRMALayer(mapView);
  const classificationField =
    resolveFieldName(layer, ["classification", "Classification", "CLASSIFICATION", "category", "Category", "CATEGORY"])
    ?? "classification";
  const stateWhereClause = await buildStateWhereClause(layer, stateFilter);

  if (classifications.length === 0) {
    layer.definitionExpression = stateFilter.trim() ? (stateWhereClause ?? "") : "";

    const resetQuery = layer.createQuery();
    resetQuery.where = layer.definitionExpression || "1=1";
    resetQuery.outSpatialReference = mapView.spatialReference;

    const resetExtent = await layer.queryExtent(resetQuery);
    if (resetExtent.extent) {
      await mapView.goTo(resetExtent.extent.expand(1.15), { duration: 1000 });
    }

    return;
  }

  const clauses = [
    classifications.length === 1
      ? `${classificationField} = '${escapeSqlString(classifications[0])}'`
      : `${classificationField} IN (${classifications.map((classification) => `'${escapeSqlString(classification)}'`).join(", ")})`,
  ];
  if (stateFilter.trim() && stateWhereClause && stateWhereClause !== "1=1") {
    clauses.push(stateWhereClause);
  }

  const whereClause = clauses.join(" AND ");
  layer.definitionExpression = whereClause;

  const extentQuery = layer.createQuery();
  extentQuery.where = whereClause;
  extentQuery.outSpatialReference = mapView.spatialReference;

  const extentResult = await layer.queryExtent(extentQuery);
  if (extentResult.extent) {
    await mapView.goTo(extentResult.extent.expand(1.15), { duration: 1000 });
  }

  void flashFilteredReports(mapView, layer);
};

const applyChartScopeToMap = async (
  mapView: MapView,
  whereClause: string,
): Promise<void> => {
  const layer = await getOrAddRMALayer(mapView);
  layer.definitionExpression = whereClause === "1=1" ? "" : whereClause;

  if (whereClause === "1=1") {
    return;
  }

  const extentQuery = layer.createQuery();
  extentQuery.where = whereClause;
  extentQuery.outSpatialReference = mapView.spatialReference;

  const extentResult = await layer.queryExtent(extentQuery);
  if (extentResult.extent) {
    await mapView.goTo(extentResult.extent.expand(1.15), { duration: 1000 });
  }

  void flashFilteredReports(mapView, layer);
};

/**
 * Creates (or replaces) a floating panel in the DOM and renders a
 * horizontal bar chart into it using Chart.js.
 */
function showChartPanel(
  title: string,
  labels: string[],
  values: number[],
  chartOptions: ChartPanelOptions,
): void {
  // Remove any previously shown panel
  document.getElementById(PANEL_ID)?.remove();

  /* ---- Outer panel ---- */
  const panel = document.createElement("div");
  panel.id = PANEL_ID;
  Object.assign(panel.style, {
    position: "absolute",
    left: "16px",
    right: "16px",
    bottom: "16px",
    maxHeight: "40%",
    background: "linear-gradient(180deg, rgba(245,248,243,0.98), rgba(235,241,233,0.96))",
    border: "1px solid rgba(45,90,61,0.16)",
    borderRadius: "20px",
    boxShadow: "0 18px 42px rgba(15,31,20,0.24)",
    zIndex: "9999",
    fontFamily: "'Avenir Next', Arial, sans-serif",
    overflow: "hidden",
    display: "flex",
    flexDirection: "column",
  });

  /* ---- Header ---- */
  const header = document.createElement("div");
  Object.assign(header.style, {
    background: "linear-gradient(135deg, #1f3b29, #2d5a3d 55%, #456b4a)",
    color: "#fff",
    padding: "8px 12px",
    display: "flex",
    justifyContent: "space-between",
    alignItems: "flex-start",
    gap: "8px",
  });

  const headerText = document.createElement("div");
  Object.assign(headerText.style, {
    display: "flex",
    flexDirection: "column",
    gap: "2px",
  });

  const titleSpan = document.createElement("span");
  titleSpan.textContent = title;
  Object.assign(titleSpan.style, {
    fontSize: "12px",
    fontWeight: "600",
    letterSpacing: "0.01em",
  });
  headerText.appendChild(titleSpan);

  const subtitleSpan = document.createElement("span");
  subtitleSpan.textContent = "Click one or more bars to toggle the map filter.";
  Object.assign(subtitleSpan.style, {
    fontSize: "9px",
    color: "rgba(247,251,244,0.78)",
    lineHeight: "1.25",
  });
  headerText.appendChild(subtitleSpan);

  header.appendChild(headerText);

  const controls = document.createElement("div");
  Object.assign(controls.style, {
    display: "flex",
    alignItems: "center",
    gap: "8px",
    flexShrink: "0",
  });

  const toggleBtn = document.createElement("button");
  let isMinimized = false;
  Object.assign(toggleBtn.style, {
    background: "rgba(255,255,255,0.14)",
    border: "1px solid rgba(255,255,255,0.14)",
    borderRadius: "999px",
    color: "#fff",
    cursor: "pointer",
    fontSize: "16px",
    fontWeight: "700",
    lineHeight: "1",
    padding: "4px 9px",
    minWidth: "34px",
    flexShrink: "0",
  });

  const closeBtn = document.createElement("button");
  closeBtn.textContent = "✕";
  Object.assign(closeBtn.style, {
    background: "rgba(255,255,255,0.14)",
    border: "1px solid rgba(255,255,255,0.14)",
    borderRadius: "999px",
    color: "#fff",
    cursor: "pointer",
    fontSize: "13px",
    lineHeight: "1",
    padding: "5px 8px",
    flexShrink: "0",
  });
  closeBtn.setAttribute("aria-label", "Close chart");
  closeBtn.addEventListener("click", () => panel.remove());

  controls.append(toggleBtn, closeBtn);
  header.appendChild(controls);

  /* ---- Content area ---- */
  const body = document.createElement("div");
  Object.assign(body.style, {
    padding: "12px 14px 14px",
    background: "transparent",
    overflowY: "auto",
    flex: "1",
    display: "block",
  });

  const chartFrame = document.createElement("div");
  Object.assign(chartFrame.style, {
    padding: "10px 12px",
    borderRadius: "16px",
    background: "rgba(255,255,255,0.88)",
    border: "1px solid rgba(45,90,61,0.12)",
    boxShadow: "inset 0 1px 0 rgba(255,255,255,0.8)",
    overflowX: "hidden",
    overflowY: "auto",
    maxHeight: "300px",
  });

  const mapArea = document.querySelector(".map-area");
  const containerWidth = Math.max((mapArea?.clientWidth ?? window.innerWidth) - 72, 320);
  const canvasWidth = containerWidth;
  const canvasHeight = Math.min(Math.max(220, labels.length * 30), 300);
  const canvas = document.createElement("canvas");
  canvas.width = canvasWidth;
  canvas.height = canvasHeight;
  canvas.style.display = "block";
  canvas.style.width = `${canvasWidth}px`;
  canvas.style.height = `${canvasHeight}px`;
  chartFrame.appendChild(canvas);

  panel.appendChild(header);
  body.appendChild(chartFrame);
  panel.appendChild(body);
  (document.querySelector(".map-area") ?? document.body).appendChild(panel);

  const syncPanelVisibility = (): void => {
    body.style.display = isMinimized ? "none" : "block";
    subtitleSpan.style.display = isMinimized ? "none" : "block";
    panel.style.maxHeight = isMinimized ? "unset" : "40%";
    toggleBtn.textContent = isMinimized ? "+" : "-";
    toggleBtn.setAttribute("aria-label", isMinimized ? "Reopen chart" : "Minimize chart");
  };

  toggleBtn.addEventListener("click", () => {
    isMinimized = !isMinimized;
    syncPanelVisibility();
  });
  syncPanelVisibility();

  /* ---- Chart.js ---- */
  const colours = labels.map((_, i) => BAR_COLOURS[i % BAR_COLOURS.length]);

  const wrappedLabels = labels.map((label) => {
    const words = label.split(" ");
    const lines: string[] = [];
    for (let i = 0; i < words.length; i += 2) {
      lines.push(words.slice(i, i + 2).join(" "));
    }
    return lines.length > 1 ? lines : label;
  });

  const data: ChartData<"bar"> = {
    labels: wrappedLabels,
    datasets: [
      {
        label: "Reports",
        data: values,
        backgroundColor: colours,
        borderColor: colours,
        borderWidth: 1,
        borderRadius: 4,
        borderSkipped: false,
      },
    ],
  };

  const selectedLabels = new Set<string>();

  const toggleClassificationSelection = (classificationIndex: number): void => {
    const classification = labels[classificationIndex];
    if (!classification) {
      return;
    }

    if (selectedLabels.has(classification)) {
      selectedLabels.delete(classification);
    } else {
      selectedLabels.add(classification);
    }

    syncSelectionStyles(chart);
    chart.update();

    void applyClassificationFilter(
      chartOptions.mapView,
      Array.from(selectedLabels),
      chartOptions.stateFilter,
    ).catch((error) => {
      console.error("Failed to filter RMA reports by classification", error);
    });
  };

  const syncSelectionStyles = (chart: Chart<"bar">): void => {
    const dataset = chart.data.datasets[0];
    if (!dataset) {
      return;
    }

    const hasSelection = selectedLabels.size > 0;
    dataset.backgroundColor = labels.map((label, index) => {
      const colour = BAR_COLOURS[index % BAR_COLOURS.length];
      if (!hasSelection || selectedLabels.has(label)) {
        return colour;
      }

      return `${colour}33`;
    });
    dataset.borderColor = labels.map((label, index) => {
      const colour = BAR_COLOURS[index % BAR_COLOURS.length];
      return selectedLabels.has(label) ? "#1b4332" : colour;
    });
    dataset.borderWidth = labels.map((label) => (selectedLabels.has(label) ? 2 : 1));
  };

  const valueLabelPlugin: Plugin<"bar"> = {
    id: "classificationValueLabels",
    afterDatasetsDraw(chart) {
      const dataset = chart.data.datasets[0];
      if (!dataset) {
        return;
      }

      const numericValues = dataset.data.map((value) => Number(value));
      const meta = chart.getDatasetMeta(0);
      const { ctx, chartArea } = chart;

      ctx.save();
      ctx.font = "10px 'Avenir Next', Arial, sans-serif";
      ctx.textBaseline = "middle";

      meta.data.forEach((bar, index) => {
        const { x, y } = bar.tooltipPosition(false);
        if (x === null || y === null) {
          return;
        }

        const reportCount = numericValues[index].toLocaleString();
        const naturalX = x + 10;
        const overflows = naturalX + ctx.measureText(reportCount).width > chartArea.right - 6;

        ctx.textAlign = overflows ? "right" : "left";
        ctx.fillStyle = selectedLabels.size === 0 || selectedLabels.has(labels[index]) ? "#243228" : "#7b877f";
        ctx.fillText(reportCount, overflows ? chartArea.right - 6 : naturalX, y);
      });

      ctx.restore();
    },
  };

  const options: ChartOptions<"bar"> = {
    indexAxis: "y",
    responsive: false,
    animation: {
      duration: 180,
    },
    onHover: (_event, elements) => {
      canvas.style.cursor = elements.length > 0 ? "pointer" : "default";
    },
    onClick: (event, elements, chart) => {
      const selectedElement = elements[0]
        ?? chart.getElementsAtEventForMode(event, "nearest", { axis: "y", intersect: false }, false)[0];
      if (!selectedElement) {
        return;
      }

      toggleClassificationSelection(selectedElement.index);
    },
    interaction: {
      intersect: false,
      mode: "nearest",
      axis: "y",
    },
    plugins: {
      legend: { display: false },
      title: { display: false },
      tooltip: {
        backgroundColor: "#1f3b29",
        borderColor: "rgba(247,251,244,0.14)",
        borderWidth: 1,
        titleColor: "#f7fbf4",
        bodyColor: "#eaf2ea",
        displayColors: false,
        padding: 12,
        callbacks: {
          title: (items) => labels[items[0]?.dataIndex ?? 0] ?? "Classification",
          label: (ctx) => `${(ctx.raw as number).toLocaleString()} reports`,
        },
      },
    },
    scales: {
      x: {
        beginAtZero: true,
        grid: { color: "rgba(45,90,61,0.08)" },
        border: { display: false },
        ticks: {
          color: "#4e5a51",
          font: { size: 11 },
          padding: 8,
        },
      },
      y: {
        grid: { display: false },
        border: { display: false },
        ticks: {
          color: "#1e2c23",
          font: { size: 11 },
          autoSkip: false,
          padding: 10,
        },
      },
    },
    layout: { padding: { top: 8, left: 0, right: 6, bottom: 0 } },
  };

  const chart = new Chart(canvas, { type: "bar", data, options, plugins: [valueLabelPlugin] });
  syncSelectionStyles(chart);
  chart.update();
}

/**
 * --- Node 2: "queryAndRenderChart" ---
 * Queries the feature service for classification counts and renders the chart.
 */
const queryAndRenderChart = async (
  state: ClassificationChartStateType,
  config?: RunnableConfig,
): Promise<Partial<ClassificationChartStateType>> => {
  const configurable = config?.configurable;
  const context = configurable?.context as ClassificationChartContext;
  if (!context?.mapView) {
    throw new Error("ClassificationChart context with mapView is required in configurable context");
  }

  const { stateFilter } = state;
  const hasStateFilter = stateFilter.trim().length > 0;

  await sendTraceMessage(
    {
      text: hasStateFilter
        ? `Classification Chart Agent: querying classifications for ${stateFilter}`
        : "Classification Chart Agent: querying classifications for all states",
    },
    config,
  );

  let layer: FeatureLayer;
  try {
    layer = await getOrAddRMALayer(context.mapView);
  } catch (error) {
    const message = (error as Error).message;
    await sendTraceMessage({ text: `Classification Chart Agent: failed to load layer: ${message}` }, config);
    return {
      outputMessage: "I couldn't access the RMA reports layer to build the classification chart right now.",
    };
  }

  // Build where clause
  let whereClause = "1=1";
  if (hasStateFilter) {
    try {
      whereClause = (await buildStateWhereClause(layer, stateFilter, config)) ?? "1=1";
    } catch (error) {
      const message = (error as Error).message;
      await sendTraceMessage({ text: `Classification Chart Agent: state filter failed: ${message}` }, config);
      return {
        outputMessage: `I couldn't narrow the classification chart to ${stateFilter} right now. ${message}`,
      };
    }
  }

  const classificationFieldName =
    resolveFieldName(layer, ["classification", "Classification", "CLASSIFICATION", "category", "Category", "CATEGORY"])
    ?? "classification";

  // Statistics query: count per classification
  const statsQuery = layer.createQuery();
  statsQuery.where = whereClause;
  statsQuery.outStatistics = [
    {
      statisticType: "count",
      onStatisticField: "OBJECTID",
      outStatisticFieldName: "incident_count",
    },
  ];
  statsQuery.groupByFieldsForStatistics = [classificationFieldName];
  statsQuery.orderByFields = ["incident_count DESC"];

  await sendTraceMessage({ text: "Classification Chart Agent: fetching data" }, config);
  let result;
  try {
    result = await layer.queryFeatures(statsQuery);
  } catch (error) {
    const message = (error as Error).message;
    await sendTraceMessage({ text: `Classification Chart Agent: query failed: ${message}` }, config);
    return {
      outputMessage: hasStateFilter
        ? `I couldn't query the classification breakdown for ${stateFilter} right now. The data service returned: ${message}`
        : `I couldn't query the classification breakdown right now. The data service returned: ${message}`,
    };
  }

  if (result.features.length === 0) {
    return {
      outputMessage: hasStateFilter
        ? `No RMA fraud reports found for ${stateFilter}.`
        : "No RMA fraud report data found.",
    };
  }

  // Sort by count descending
  const rows = result.features
    .map((f) => ({
      label: String(f.attributes[classificationFieldName] ?? "Unknown"),
      count: Number(f.attributes["incident_count"]),
    }))
    .sort((a, b) => b.count - a.count);

  const labels = rows.map((r) => r.label);
  const values = rows.map((r) => r.count);
  const total = values.reduce((s, v) => s + v, 0);

  const chartTitle = hasStateFilter
    ? `USDA RMA Fraud Reports by Classification — ${stateFilter}`
    : "USDA RMA Fraud Reports by Classification (All States)";

  await sendTraceMessage({ text: "Classification Chart Agent: rendering chart" }, config);

  try {
    await applyChartScopeToMap(context.mapView, whereClause);
  } catch (error) {
    await sendTraceMessage(
      { text: `Classification Chart Agent: map scope update failed: ${(error as Error).message}` },
      config,
    );
  }

  // Inject the floating chart panel into the page
  showChartPanel(chartTitle, labels, values, {
    mapView: context.mapView,
    stateFilter,
  });

  // Return a concise text summary for the chat
  const topRows = rows.slice(0, 5);
  const summaryLines = [
    `Chart displayed! Here are the top fraud categories${hasStateFilter ? ` in ${stateFilter}` : ""}:`,
    "",
    ...topRows.map(
      (r) => `- **${r.label}**: ${r.count.toLocaleString()} (${((r.count / total) * 100).toFixed(1)}%)`,
    ),
    "",
    `**Total across all categories: ${total.toLocaleString()} reports**`,
  ];

  return { outputMessage: summaryLines.join("\n") };
};

/**
 * --- Graph builder ---
 */
const createClassificationChartAgentGraph = (): StateGraph<ClassificationChartStateType> => {
  const graph = new StateGraph(ClassificationChartState)
    .addNode("extractChartParams", extractChartParams)
    .addNode("queryAndRenderChart", queryAndRenderChart)
    .addEdge(START, "extractChartParams")
    .addEdge("extractChartParams", "queryAndRenderChart")
    .addEdge("queryAndRenderChart", END);

  return graph as StateGraph<ClassificationChartStateType>;
};

/**
 * --- Agent registration ---
 */
const ClassificationChartAgentDescription = String.raw`- **RMA Classification Chart** — User wants a chart or visual summary of the types (classifications) of USDA RMA fraud reports. The agent queries the RMA Reports feature service, counts reports per classification category, and renders a horizontal bar chart.
  Can optionally filter by a specific US state.
  _Examples:_
  - "Show me a chart of RMA fraud report types" → bar chart for all states
  - "What types of fraud reports are most common in Iowa?" → bar chart filtered to Iowa
  - "Give me a breakdown of RMA fraud classifications" → bar chart + summary`;

const ClassificationChartAgent: AgentRegistration = {
  id: "classificationChart",
  name: "RMA Classification Chart Agent",
  description: ClassificationChartAgentDescription,
  createGraph: createClassificationChartAgentGraph,
  workspace: ClassificationChartState,
};

export { ClassificationChartAgent, type ClassificationChartContext };
