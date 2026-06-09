import { StateGraph, START, END, Annotation, messagesStateReducer, NodeInterrupt } from "@langchain/langgraph/web";
import { invokeStructuredPrompt, sendTraceMessage } from "@arcgis/ai-components/utils/index.js";
import type { AgentRegistration, ChatHistory, UiInterrupt } from "@arcgis/ai-components/utils/index.js";
import type { RunnableConfig } from "@langchain/core/runnables";
import z from "zod";
import type { CustomConfigurableType } from "@arcgis/ai-components/utils/index.js";
import MapView from "@arcgis/core/views/MapView.js";
import FeatureLayer from "@arcgis/core/layers/FeatureLayer.js";
import Graphic from "@arcgis/core/Graphic.js";
import Point from "@arcgis/core/geometry/Point.js";
import * as locator from "@arcgis/core/rest/locator.js";

const RMA_FEATURE_SERVICE_URL =
  "https://services.arcgis.com/hRUr1F8lE8Jq2uJo/arcgis/rest/services/RMA_Reports/FeatureServer/0";
const GEOCODE_URL =
  "https://geocode.arcgis.com/arcgis/rest/services/World/GeocodeServer";

/**
 * --- Types ---
 */
interface ServiceMaintenanceTicket {
  category: "Misrepresentation" | "False Claims" | "Agent Fraud" | "Production Fraud" | "Policy Fraud" | "Premium Evasion" | "Identity Fraud" | "Other";
  address: string;
  state: string;
  notes: string;
  severity:  "High" | "Low" | "Medium";
  CreationDate?: Date;
}

/**
 * Context required by the Maintenance Service Agent.
 * Supplied by the application via the agent `getContext()` provider.
 */
type ServiceMaintenanceContext = {
  mapView: MapView;
};

/**
 * --- State ---
 * inputMessages: comes from global context
 * outputMessages: goes back to global context
 * ticket: structured Maintenance report for this agent
 */
const ServiceMaintenanceState = Annotation.Root({
  messages: Annotation<ChatHistory>({
    reducer: messagesStateReducer,
    default: () => [],
  }),
  // Accumulates user-visible output across graph nodes.
  // Each node may append text to `outputMessage`; the final value is
  // concatenated in execution order and returned to the orchestrator.
  // Only plain text should be written here (no tool messages or tool calls).
  outputMessage: Annotation<string>({
    reducer: (current = "", update) =>
      typeof update === "string" && update.trim() ? (current ? `${current}\n\n${update}` : update) : current,
    default: () => "",
  }),
  ticket: Annotation<ServiceMaintenanceTicket | null>({
    reducer: (_current, update) => update ?? null,
    default: () => null,
  }),
  location: Annotation<Point | null>({
    reducer: (_current, update) => update ?? null,
    default: () => null,
  }),
});

type ServiceMaintenanceGraphStateType = typeof ServiceMaintenanceState.State;

/**
 * --- Prompt ---
 */
const serviceMaintenanceIncidentPrompt = String.raw`
You are an assistant that logs USDA Risk Management Agency (RMA) fraud and violation reports.

From the user's message, extract:
- "category": one of the following categories: "Misrepresentation", "False Claims", "Agent Fraud", "Production Fraud", "Policy Fraud", "Premium Evasion", "Identity Fraud", or "Other". If you can't determine a category, use "Other".
- "notes": any additional details about the suspected fraud or violation that might be helpful for investigators.
- "severity": the severity of the issue, which can be "Low", "Medium", or "High". If you can't determine severity, default to "Medium".
- "address": the location or address as a single line (e.g. "1234 Farm Road, Ames, Iowa").

If the user gives a landmark, farm name, or partial address, normalize it as best you can into one line.
If you truly cannot find an address, set "address" to "unknown".
`;

/**
 * --- Node 1: "extractMaintenance" ---
 *  Looks at the user message, LLM extracts the issue + address.
 */
const extractMaintenanceLLM = async (
  state: ServiceMaintenanceGraphStateType,
  config?: RunnableConfig,
): Promise<Partial<ServiceMaintenanceGraphStateType>> => {
  await sendTraceMessage({ text: "Maintenance: extracting category, notes, severity, and address" }, config);

  const incidentSchema = z.object({
    category: z.enum(["Misrepresentation", "False Claims", "Agent Fraud", "Production Fraud", "Policy Fraud", "Premium Evasion", "Identity Fraud", "Other"]),
    notes: z.string(),
    severity: z.enum(["Low", "Medium", "High"]),
    address: z.string(),
  });

  const response = await invokeStructuredPrompt({
    promptText: serviceMaintenanceIncidentPrompt,
    modelTier: "default",
    messages: state.messages,
    schema: incidentSchema,
  });

  const category = (response.category?.trim() || "Other") as ServiceMaintenanceTicket["category"];
  const notes = response.notes?.trim() || "";
  const severity = (response.severity?.trim() || "Medium") as ServiceMaintenanceTicket["severity"];
  const address = response.address?.trim() || "unknown";

  const ticket: ServiceMaintenanceTicket = {
    category,
    notes,
    severity,
    address,
    state: "",
    CreationDate: new Date(),
  };

  return {
    ticket,
  };
};

/**
 * --- Node 2: "requestAddressMaintenance" ---
 *  If the extracted address is unknown, interrupts to ask the user for more details.
 *  When resumed, updates the ticket with the user-provided address.
 */
const requestAddressMaintenance = (
  state: ServiceMaintenanceGraphStateType,
  config: RunnableConfig,
): Partial<ServiceMaintenanceGraphStateType> => {
  const ticket = state.ticket;

  if (!ticket || ticket.address !== "unknown") {
    // Address is known — nothing to do
    return {};
  }

  const { hitlResponse } = config.configurable as CustomConfigurableType;

  if (hitlResponse?.agentId !== "serviceMaintenance" || hitlResponse.id !== "requestAddress") {
    const interrupt: UiInterrupt = {
      agentId: ServiceMaintenanceAgent.id,
      id: "requestAddress",
      kind: "textInput",
      message: "I wasn't able to identify a location from your message. Please provide the address or location of the suspected fraud (e.g. \"1234 Farm Road, Ames, Iowa\").",
    };
    throw new NodeInterrupt(interrupt);
  }

  // User provided an address — update the ticket
  const userAddress = (hitlResponse.payload as string)?.trim() || "unknown";
  return {
    ticket: { ...ticket, address: userAddress },
  };
};

/**
 * --- Node 3: "approvalMaintenance" ---
 *  Asks the user to confirm before persisting the ticket.
 */
const approvalMaintenance = (
  state: ServiceMaintenanceGraphStateType,
  config: RunnableConfig,
): Partial<ServiceMaintenanceGraphStateType> => {
  const ticket = state.ticket;

  if (!ticket) {
    // If no ticket was extracted, skip
    return state;
  }

  const { hitlResponse } = config.configurable as CustomConfigurableType;

  // Check if we already have a  response for this approval
  if (hitlResponse?.agentId !== "serviceMaintenance" || hitlResponse.id !== "approveMaintenanceTicket") {
    const userFriendlyTime = ticket.CreationDate?.toLocaleString();

    const confirmationMessage = [
      "I've prepared the following RMA Fraud Report:",
      "",
      `- Category: ${ticket.category}`,
      `- Address: ${ticket.address}`,
      "",
      "Are you sure you want to proceed?",
    ].join("\n");

    const interrupt: UiInterrupt = {
      agentId: ServiceMaintenanceAgent.id,
      id: "approveMaintenanceTicket",
      kind: "singleSelection",
      message: confirmationMessage,
      metadata: ["Yes", "No", "Maybe later"], // options for the user to choose from
    };

    throw new NodeInterrupt(interrupt);
  }

  // User has responded - check their answer
  const approved = hitlResponse.payload === "Yes";

  if (!approved) {
    return {
      outputMessage:
        "Okay, I've cancelled the Maintenance report. Let me know if you'd like to submit a different report.",
      ticket: null, // Clear the ticket
    };
  }

  return state;
};

/**
 * --- Node 4: "geocodeMaintenance" ---
 *  Geocodes the ticket address to a Point geometry.
 */
const geocodeMaintenance = async (
  state: ServiceMaintenanceGraphStateType,
  config?: RunnableConfig,
): Promise<Partial<ServiceMaintenanceGraphStateType>> => {
  const ticket = state.ticket;
  if (!ticket || ticket.address === "unknown") {
    return { location: null };
  }

  await sendTraceMessage({ text: `Maintenance: geocoding address "${ticket.address}"` }, config);

  const results = await locator.addressToLocations(GEOCODE_URL, {
    address: { SingleLine: ticket.address },
    maxLocations: 1,
    outFields: ["*"],
  });

  if (results && results.length > 0) {
    const topResult = results[0];
    const point = topResult.location as Point;
    const region = String(topResult.attributes?.["Region"] ?? topResult.attributes?.["RegionAbbr"] ?? "");
    await sendTraceMessage({ text: `Maintenance: geocoded to (${point.longitude?.toFixed(5)}, ${point.latitude?.toFixed(5)}) — state: ${region || "unknown"}` }, config);
    return {
      location: point,
      ticket: state.ticket ? { ...state.ticket, state: region } : null,
    };
  }

  await sendTraceMessage({ text: "Maintenance: geocoding failed, falling back to map center" }, config);
  return { location: null };
};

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

async function saveMaintenanceTicketToDb(
  ticket: ServiceMaintenanceTicket,
  location: Point,
  mapView: MapView,
): Promise<void> {
  const reportedAtEpoch = ticket.CreationDate || Date.now();

  // Use the layer that is already on the map so the new feature appears immediately
  const layer = await getOrAddRMALayer(mapView);

  const features = [
    new Graphic({
      geometry: location,
      attributes: {
        classification: ticket.category,
        report_text: ticket.notes,
        Priority: ticket.severity,
        address: ticket.address,
        state: ticket.state ?? "",
        submission_datetime: reportedAtEpoch,
      },
    }),
  ];

  const editsResults = await layer.applyEdits({
    addFeatures: features,
  });

  if (editsResults?.addFeatureResults.length === 0) {
    throw new Error("Failed to add Maintenance ticket to the database.");
  }

  // Refresh the layer so the new point renders on the map
  layer.refresh();
}

/**
 * --- Node 2: "persistMaintenance" ---
 *  Writes the ticket to the database and returns a confirmation message.
 */
const persistMaintenance = async (
  state: ServiceMaintenanceGraphStateType,
  config?: RunnableConfig,
): Promise<Partial<ServiceMaintenanceGraphStateType>> => {
  await sendTraceMessage({ text: "Maintenance: persisting ticket" }, config);

  const ticket = state.ticket;

  if (!ticket) {
    return {
      outputMessage:
        "I couldn't create a maintenance ticket from that message. Please describe the issue and include an address.",
    };
  }

  const configurable = config?.configurable;
  const context = configurable?.context as ServiceMaintenanceContext;
  if (!context?.mapView) {
    throw new Error("Maintenance context with mapView is required in configurable context");
  }

  // Use geocoded location — Point is reconstructed fresh (avoids serialization issues)
  const rawLocation = state.location;
  const location = rawLocation
    ? new Point({ longitude: rawLocation.longitude, latitude: rawLocation.latitude })
    : new Point({ longitude: context.mapView.center.longitude, latitude: context.mapView.center.latitude });

  try {
    await saveMaintenanceTicketToDb(ticket, location, context.mapView);
    await sendTraceMessage({ text: "Maintenance: Incident reported" }, config);
  } catch (e) {
    throw new Error(`Failed to save Maintenance ticket: ${(e as Error).message}`);
  }

  // Zoom the map to the newly added point
  await context.mapView.goTo(
    { target: location, zoom: 17 },
    { duration: 1000 },
  );

  const humanReadableTime = ticket.CreationDate?.toLocaleString();

  const reply = [
    "Thank you for your submission. The RMA fraud report has been submitted and a ticket has been created. Here's what we recorded:",
    "",
    `- Category: ${ticket.category}`,
    `- Notes: ${ticket.notes}`,
    `- Severity: ${ticket.severity}`,
    `- Address: ${ticket.address}`,
    `- Time reported: ${humanReadableTime}`,
  ].join("\n");

  return {
    outputMessage: reply,
  };
};

/**
 * --- Graph builder ---
 */
const createServiceMaintenanceAgentGraph = (): StateGraph<ServiceMaintenanceGraphStateType> => {
  const graph = new StateGraph(ServiceMaintenanceState)
    .addNode("extractMaintenanceLLM", extractMaintenanceLLM)
    .addNode("requestAddressMaintenance", requestAddressMaintenance)
    .addNode("geocodeMaintenance", geocodeMaintenance)
    .addNode("approvalMaintenance", approvalMaintenance)
    .addNode("persistMaintenance", persistMaintenance)
    .addEdge(START, "extractMaintenanceLLM")
    .addEdge("extractMaintenanceLLM", "requestAddressMaintenance")
    .addEdge("requestAddressMaintenance", "approvalMaintenance")
    .addEdge("approvalMaintenance", "geocodeMaintenance")
    .addEdge("geocodeMaintenance", "persistMaintenance")
    .addEdge("persistMaintenance", END);

  return graph as StateGraph<ServiceMaintenanceGraphStateType>;
};

/**
 * --- Agent registration ---
 */
const ServiceMaintenanceAgentDescription = String.raw`- **RMA Fraud Report** — User wants to report a USDA Risk Management Agency (RMA) fraud or violation, such as misrepresentation of acreage, false claims, agent misconduct, production fraud, or other policy violations. The assistant should extract the fraud category, severity, notes, and address from the user message. The assistant should then ask the user to confirm before submitting the report.

  The agent extracts the fraud category, severity, notes, and location from the user request, timestamps it with the current time, and writes an RMA fraud report to the database.
  _Example: "A farmer is misrepresenting acreage at 1234 County Road, Ames, Iowa"_
  → Category: "Misrepresentation"
  → Notes: "Farmer claiming more acres than actually planted"
  → Severity: "High"
  → Address: "1234 County Road, Ames, Iowa"
  → Time reported: [current time when the agent runs].`;

const ServiceMaintenanceAgent: AgentRegistration = {
  id: "serviceMaintenance",
  name: "Maintenance Service Agent",
  description: ServiceMaintenanceAgentDescription,
  createGraph: createServiceMaintenanceAgentGraph,
  workspace: ServiceMaintenanceState,
};

export { ServiceMaintenanceAgent, type ServiceMaintenanceContext };
