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

type HighPriorityContext = {
  mapView: MapView;
};

const HighPriorityState = Annotation.Root({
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
  stateFilter: Annotation<string>({
    reducer: (_current, update) => update ?? "",
    default: () => "",
  }),
});

type HighPriorityStateType = typeof HighPriorityState.State;

const highPriorityPrompt = String.raw`
You are an assistant helping users inspect high-priority USDA RMA fraud reports.

From the user's message, extract:
- "stateFilter": if the user wants to limit the results to a specific US state, return the full state name (e.g. "Iowa").
  Otherwise return an empty string "".
`;

const extractHighPriorityParams = async (
  state: HighPriorityStateType,
  config?: RunnableConfig,
): Promise<Partial<HighPriorityStateType>> => {
  await sendTraceMessage({ text: "High Priority Agent: extracting query parameters" }, config);

  const schema = z.object({
    stateFilter: z.string(),
  });

  const response = await invokeStructuredPrompt({
    promptText: highPriorityPrompt,
    modelTier: "default",
    messages: state.messages,
    schema,
  });

  return { stateFilter: response.stateFilter ?? "" };
};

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
    throw new Error("MapView must have a map before querying RMA reports");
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

const buildStateWhereClause = async (layer: FeatureLayer, stateFilter: string): Promise<string> => {
  const trimmedStateFilter = stateFilter.trim();
  if (!trimmedStateFilter) {
    return "1=1";
  }

  const stateField = resolveFieldName(layer, ["state", "STATE", "State", "state_name", "STATE_NAME", "ST"]);
  if (stateField) {
    return `${stateField} = '${escapeSqlString(trimmedStateFilter)}'`;
  }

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

  const [rmaResult, statesResult] = await Promise.all([
    layer.queryFeatures(rmaQuery),
    statesLayer.queryFeatures(statesQuery),
  ]);

  const stateGeometry = statesResult.features[0]?.geometry;
  if (!stateGeometry) {
    return "1=0";
  }

  const matchingObjectIds = rmaResult.features
    .filter((feature) => {
      try {
        return Boolean(feature.geometry && geometryEngine.contains(stateGeometry, feature.geometry));
      } catch {
        return false;
      }
    })
    .map((feature) => Number(feature.attributes[objectIdField]))
    .filter((objectId) => Number.isFinite(objectId));

  return matchingObjectIds.length > 0 ? `${objectIdField} IN (${matchingObjectIds.join(",")})` : "1=0";
};

const queryHighPriorityReports = async (
  state: HighPriorityStateType,
  config?: RunnableConfig,
): Promise<Partial<HighPriorityStateType>> => {
  const configurable = config?.configurable;
  const context = configurable?.context as HighPriorityContext;
  if (!context?.mapView) {
    throw new Error("HighPriority context with mapView is required in configurable context");
  }

  const { stateFilter } = state;
  const hasStateFilter = stateFilter.trim().length > 0;

  await sendTraceMessage(
    {
      text: hasStateFilter
        ? `High Priority Agent: querying high-priority reports for ${stateFilter}`
        : "High Priority Agent: querying all high-priority reports",
    },
    config,
  );

  let layer: FeatureLayer;
  try {
    layer = await getOrAddRMALayer(context.mapView);
  } catch (error) {
    return {
      outputMessage: `I couldn't access the RMA reports layer right now. ${(error as Error).message}`,
    };
  }

  const priorityField = resolveFieldName(layer, ["Priority", "priority", "PRIORITY", "severity", "Severity", "SEVERITY"]);
  const classificationField =
    resolveFieldName(layer, ["classification", "Classification", "CLASSIFICATION", "category", "Category", "CATEGORY"])
    ?? "classification";

  if (!priorityField) {
    return {
      outputMessage: "I couldn't identify the priority field needed to find high-priority reports.",
    };
  }

  let stateWhereClause = "1=1";
  if (hasStateFilter) {
    try {
      stateWhereClause = await buildStateWhereClause(layer, stateFilter);
    } catch (error) {
      return {
        outputMessage: `I couldn't narrow the high-priority reports to ${stateFilter} right now. ${(error as Error).message}`,
      };
    }
  }

  const whereClauses = [`${priorityField} = 'High'`];
  if (hasStateFilter && stateWhereClause !== "1=1") {
    whereClauses.push(stateWhereClause);
  }
  const whereClause = whereClauses.join(" AND ");

  layer.definitionExpression = whereClause;

  const extentQuery = layer.createQuery();
  extentQuery.where = whereClause;
  extentQuery.outSpatialReference = context.mapView.spatialReference;

  const statsQuery = layer.createQuery();
  statsQuery.where = whereClause;
  statsQuery.outStatistics = [
    {
      statisticType: "count",
      onStatisticField: layer.objectIdField || "OBJECTID",
      outStatisticFieldName: "incident_count",
    },
  ];
  statsQuery.groupByFieldsForStatistics = [classificationField];
  statsQuery.orderByFields = ["incident_count DESC"];

  let result;
  try {
    result = await layer.queryFeatures(statsQuery);
  } catch (error) {
    return {
      outputMessage: `I couldn't query the high-priority reports right now. The data service returned: ${(error as Error).message}`,
    };
  }

  if (result.features.length === 0) {
    return {
      outputMessage: hasStateFilter
        ? `No high-priority RMA fraud reports were found for ${stateFilter}.`
        : "No high-priority RMA fraud reports were found.",
    };
  }

  const extentResult = await layer.queryExtent(extentQuery);
  if (extentResult.extent) {
    await context.mapView.goTo(extentResult.extent.expand(1.15), { duration: 1000 });
  }

  const rows = result.features
    .map((feature) => ({
      label: String(feature.attributes[classificationField] ?? "Unknown"),
      count: Number(feature.attributes.incident_count ?? 0),
    }))
    .sort((a, b) => b.count - a.count);

  const total = rows.reduce((sum, row) => sum + row.count, 0);
  const topClassification = rows[0];
  const prefix = hasStateFilter
    ? `${total.toLocaleString()} high-priority RMA incident reports were returned for ${stateFilter}`
    : `${total.toLocaleString()} high-priority RMA incident reports were returned`;
  const topRows = rows.slice(0, 3);

  return {
    outputMessage: [
      `${prefix}, with ${topClassification.label.toLowerCase()} the most common classification.`,
      "",
      ...topRows.map((row) => `- ${row.label}: ${row.count.toLocaleString()} reports (${((row.count / total) * 100).toFixed(1)}%)`),
      "",
      "The map has been filtered and zoomed to show the matching reports.",
    ].join("\n"),
  };
};

const createHighPriorityAgentGraph = (): StateGraph<HighPriorityStateType> => {
  const graph = new StateGraph(HighPriorityState)
    .addNode("extractHighPriorityParams", extractHighPriorityParams)
    .addNode("queryHighPriorityReports", queryHighPriorityReports)
    .addEdge(START, "extractHighPriorityParams")
    .addEdge("extractHighPriorityParams", "queryHighPriorityReports")
    .addEdge("queryHighPriorityReports", END);

  return graph as StateGraph<HighPriorityStateType>;
};

const HighPriorityAgentDescription = String.raw`- **High Priority RMA Reports** — User wants to see high-priority, urgent, or severe USDA RMA fraud reports, such as "Show me high priority RMA fraud reports" or "What are the high priority RMA incidents in Iowa?".
  The agent filters the map to high-priority reports, summarizes the most common classifications, and should not list ObjectIds in the reply.`;

const HighPriorityAgent: AgentRegistration = {
  id: "highPriorityReports",
  name: "High Priority RMA Reports Agent",
  description: HighPriorityAgentDescription,
  createGraph: createHighPriorityAgentGraph,
  workspace: HighPriorityState,
};

export { HighPriorityAgent, type HighPriorityContext };