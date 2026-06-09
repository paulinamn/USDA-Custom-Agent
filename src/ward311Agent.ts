import { StateGraph, START, END, Annotation, messagesStateReducer } from "@langchain/langgraph/web";
import { invokeStructuredPrompt, sendTraceMessage } from "@arcgis/ai-components/utils/index.js";
import type { AgentRegistration, ChatHistory } from "@arcgis/ai-components/utils/index.js";
import type { RunnableConfig } from "@langchain/core/runnables";
import z from "zod";
import MapView from "@arcgis/core/views/MapView.js";
import FeatureLayer from "@arcgis/core/layers/FeatureLayer.js";
import * as geometryEngine from "@arcgis/core/geometry/geometryEngine.js";

const RMA_FEATURE_SERVICE_URL =
  "https://services.arcgis.com/hRUr1F8lE8Jq2uJo/arcgis/rest/services/RMA_Reports/FeatureServer/0";

const STATES_SERVICE_URL =
  "https://services.arcgis.com/P3ePLMYs2RVChkJx/arcgis/rest/services/USA_States_Generalized_Boundaries/FeatureServer/0";

/**
 * --- Types ---
 */
type RMAStateContext = {
  mapView: MapView;
};

/**
 * --- State ---
 */
const RMAReportsFilterState = Annotation.Root({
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
  // State names to filter to. Empty array means show all states (summary mode).
  targetStates: Annotation<string[]>({
    reducer: (_current, update) => update ?? [],
    default: () => [],
  }),
});

type RMAReportsFilterStateType = typeof RMAReportsFilterState.State;

/**
 * --- Prompt ---
 */
const stateQueryPrompt = String.raw`
You are an assistant helping users explore USDA RMA fraud report data by US state.

From the user's message, extract:
- "states": an array of US state full names (e.g. "Iowa", "Kansas") the user wants to see.
  - If the user asks about a specific state or a few states, return those full names.
  - If the user asks for all states, a comparison, or an overall summary, return an empty array [].
`;

/**
 * --- Node 1: "extractStateQuery" ---
 * Uses LLM to determine which state(s) the user is asking about.
 */
const extractStateQuery = async (
  state: RMAReportsFilterStateType,
  config?: RunnableConfig,
): Promise<Partial<RMAReportsFilterStateType>> => {
  await sendTraceMessage({ text: "RMA State Agent: extracting state selection from message" }, config);

  const schema = z.object({
    states: z.array(z.string()),
  });

  const response = await invokeStructuredPrompt({
    promptText: stateQueryPrompt,
    modelTier: "default",
    messages: state.messages,
    schema,
  });

  return { targetStates: response.states ?? [] };
};

/**
 * Finds the RMA FeatureLayer in the map, or creates and adds one.
 */
const getOrAddRMALayer = async (mapView: MapView): Promise<FeatureLayer> => {
  const existing = mapView.map.allLayers.find(
    (l) => l.type === "feature" && (l as FeatureLayer).url?.includes("RMA_Reports"),
  ) as FeatureLayer | undefined;

  if (existing) {
    if (!existing.loaded) await existing.load();
    return existing;
  }

  const layer = new FeatureLayer({ url: RMA_FEATURE_SERVICE_URL });
  mapView.map.add(layer);
  await layer.load();
  return layer;
};

/**
 * Finds the field name used for US state. Returns null if not found.
 */
const resolveStateField = (layer: FeatureLayer): string | null => {
  const candidates = ["state", "STATE", "State", "state_name", "STATE_NAME", "ST"];
  for (const name of candidates) {
    if (layer.fields.some((f) => f.name === name)) return name;
  }
  return null;
};

/**
 * --- Node 2: "queryAndFilterStates" ---
 * Queries report counts per state, applies a definition expression to the
 * map layer, and zooms to the filtered extent.
 */
const queryAndFilterStates = async (
  state: RMAReportsFilterStateType,
  config?: RunnableConfig,
): Promise<Partial<RMAReportsFilterStateType>> => {
  const configurable = config?.configurable;
  const context = configurable?.context as RMAStateContext;
  if (!context?.mapView) {
    throw new Error("RMAState context with mapView is required in configurable context");
  }

  const { mapView } = context;
  const { targetStates } = state;
  const isFiltering = targetStates.length > 0;

  await sendTraceMessage(
    {
      text: isFiltering
        ? `RMA State Agent: querying state(s) ${targetStates.join(", ")}`
        : "RMA State Agent: querying all states for summary",
    },
    config,
  );

  const layer = await getOrAddRMALayer(mapView);
  const stateField = resolveStateField(layer);

  await sendTraceMessage(
    { text: `RMA State Agent: state field = ${stateField ?? "none (will derive from address)"}` },
    config,
  );

  let stateCounts: Array<{ stateName: string; count: number }>;
  let whereClause = "1=1";

  if (stateField) {
    // --- Server-side statistics query ---
    whereClause = isFiltering
      ? `${stateField} IN (${targetStates.map((s) => `'${s.replace(/'/g, "''")}'`).join(",")})`
      : "1=1";

    const statsQuery = layer.createQuery();
    statsQuery.where = whereClause;
    statsQuery.outStatistics = [
      { statisticType: "count", onStatisticField: "OBJECTID", outStatisticFieldName: "report_count" },
    ];
    statsQuery.groupByFieldsForStatistics = [stateField];

    await sendTraceMessage({ text: "RMA State Agent: fetching report counts (server-side)" }, config);
    let statsResult;
    try {
      statsResult = await layer.queryFeatures(statsQuery);
    } catch (e) {
      return {
        outputMessage: `Sorry, I was unable to query the RMA reports data. The service returned an error: ${(e as Error).message}`,
      };
    }

    stateCounts = statsResult.features
      .map((f) => ({
        stateName: String(f.attributes[stateField] ?? "Unknown"),
        count: f.attributes["report_count"] as number,
      }))
      .sort((a, b) => a.stateName.localeCompare(b.stateName));
  } else {
    // --- Spatial join fallback: intersect RMA points with USA States polygons ---
    await sendTraceMessage(
      { text: "RMA State Agent: no state field — performing spatial join with USA States layer" },
      config,
    );

    // Query all RMA report points with geometry in WGS84
    const rmaQuery = layer.createQuery();
    rmaQuery.where = "1=1";
    rmaQuery.returnGeometry = true;
    rmaQuery.outFields = ["OBJECTID"];
    rmaQuery.outSpatialReference = { wkid: 4326 };

    let rmaResult;
    try {
      rmaResult = await layer.queryFeatures(rmaQuery);
    } catch (e) {
      return {
        outputMessage: `Sorry, I was unable to query the RMA reports data. The service returned an error: ${(e as Error).message}`,
      };
    }

    // Query state polygons from the USA States Generalized Boundaries service
    const statesLayer = new FeatureLayer({ url: STATES_SERVICE_URL });
    const statesQuery = statesLayer.createQuery();
    statesQuery.where = "1=1";
    statesQuery.returnGeometry = true;
    statesQuery.outFields = ["STATE_NAME"];
    statesQuery.outSpatialReference = { wkid: 4326 };

    let statesResult;
    try {
      statesResult = await statesLayer.queryFeatures(statesQuery);
    } catch (e) {
      return {
        outputMessage: `Sorry, I was unable to query the USA States layer. The service returned an error: ${(e as Error).message}`,
      };
    }

    await sendTraceMessage(
      { text: `RMA State Agent: spatially joining ${rmaResult.features.length} reports against ${statesResult.features.length} state polygons` },
      config,
    );

    // Assign each RMA point to a state via spatial containment
    const countMap = new Map<string, number>();
    const oidsByState = new Map<string, number[]>();

    for (const rmaFeature of rmaResult.features) {
      const point = rmaFeature.geometry;
      let foundState = "Unknown";

      if (point) {
        for (const stateFeature of statesResult.features) {
          try {
            if (geometryEngine.contains(stateFeature.geometry, point)) {
              foundState = String(stateFeature.attributes["STATE_NAME"] ?? "Unknown");
              break;
            }
          } catch {
            // skip invalid geometry pairs
          }
        }
      }

      countMap.set(foundState, (countMap.get(foundState) ?? 0) + 1);
      if (!oidsByState.has(foundState)) oidsByState.set(foundState, []);
      oidsByState.get(foundState)!.push(rmaFeature.attributes["OBJECTID"] as number);
    }

    stateCounts = Array.from(countMap.entries())
      .filter(([name]) =>
        !isFiltering || targetStates.some((s) => s.toLowerCase() === name.toLowerCase()),
      )
      .map(([stateName, count]) => ({ stateName, count }))
      .sort((a, b) => a.stateName.localeCompare(b.stateName));

    // Build OBJECTID IN (...) expression for precise map filtering
    if (isFiltering) {
      const matchingOids = targetStates.flatMap((s) => {
        const key = Array.from(oidsByState.keys()).find(
          (k) => k.toLowerCase() === s.toLowerCase(),
        );
        return key ? (oidsByState.get(key) ?? []) : [];
      });
      whereClause = matchingOids.length > 0 ? `OBJECTID IN (${matchingOids.join(",")})` : "1=0";
    }
  }

  // --- Apply definition expression to filter map layer ---
  if (isFiltering) {
    layer.definitionExpression = whereClause;

    // Zoom to the extent of the filtered features
    await sendTraceMessage({ text: "RMA State Agent: zooming to filtered reports" }, config);
    const extentQuery = layer.createQuery();
    extentQuery.where = whereClause;
    extentQuery.returnGeometry = true;
    extentQuery.outSpatialReference = mapView.spatialReference;

    const extentResult = await layer.queryExtent(extentQuery);
    if (extentResult.extent) {
      await mapView.goTo(extentResult.extent.expand(1.15), { duration: 1000 });
    }
  } else {
    // Clear any existing filter so all states are visible
    layer.definitionExpression = "";
  }

  // --- Build reply message ---
  const lines: string[] = [];

  if (isFiltering) {
    const stateLabel =
      targetStates.length === 1 ? targetStates[0] : targetStates.join(", ");
    lines.push(`Here are the RMA fraud report counts for **${stateLabel}**:`);
  } else {
    lines.push("Here is a summary of RMA fraud reports across all states:");
  }

  lines.push("");

  if (stateCounts.length === 0) {
    lines.push("No reports found for the selected state(s).");
  } else {
    const total = stateCounts.reduce((sum, s) => sum + s.count, 0);
    for (const { stateName, count } of stateCounts) {
      const pct = total > 0 ? ((count / total) * 100).toFixed(1) : "0.0";
      lines.push(`- ${stateName}: **${count.toLocaleString()}** reports (${pct}%)`);
    }
    lines.push("");
    lines.push(`**Total: ${total.toLocaleString()} reports**`);
  }

  if (isFiltering) {
    lines.push("");
    lines.push("The map has been filtered and zoomed to show only these reports.");
  }

  return { outputMessage: lines.join("\n") };
};

/**
 * --- Graph builder ---
 */
const createRMAStateAgentGraph = (): StateGraph<RMAReportsFilterStateType> => {
  const graph = new StateGraph(RMAReportsFilterState)
    .addNode("extractStateQuery", extractStateQuery)
    .addNode("queryAndFilterStates", queryAndFilterStates)
    .addEdge(START, "extractStateQuery")
    .addEdge("extractStateQuery", "queryAndFilterStates")
    .addEdge("queryAndFilterStates", END);

  return graph as StateGraph<RMAReportsFilterStateType>;
};

/**
 * --- Agent registration ---
 */
const RMAStateAgentDescription = String.raw`- **RMA State Analytics** — User wants to know how many USDA RMA fraud reports there are in a specific US state or across all states, or wants to filter the map to show only reports from a particular state.
  The agent queries the RMA Reports feature service for report counts per state, filters the map layer to the selected state(s), and zooms the map to those points.
  _Examples:_
  - "How many RMA fraud reports are in Iowa?" → filters map to Iowa, reports count
  - "Show me all RMA reports in Kansas" → filters map to Kansas and zooms to them
  - "Give me a summary of RMA reports by state" → shows counts for all states without filtering`;

const RMAStateAgent: AgentRegistration = {
  id: "rmaState",
  name: "RMA State Analytics Agent",
  description: RMAStateAgentDescription,
  createGraph: createRMAStateAgentGraph,
  workspace: RMAReportsFilterState,
};

export { RMAStateAgent, type RMAStateContext };
