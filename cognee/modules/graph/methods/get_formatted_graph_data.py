from uuid import UUID

from cognee.context_global_variables import set_database_global_context_variables
from cognee.infrastructure.databases.graph import get_graph_engine
from cognee.modules.data.exceptions.exceptions import DatasetNotFoundError
from cognee.modules.data.methods import get_authorized_dataset
from cognee.modules.users.models import User
from cognee.shared.logging_utils import get_logger

logger = get_logger(__name__)


async def get_formatted_graph_data(dataset_id: UUID, user: User):
    dataset = await get_authorized_dataset(user, dataset_id)
    if not dataset:
        raise DatasetNotFoundError(message="Dataset not found.")

    async with set_database_global_context_variables(dataset_id, dataset.owner_id):
        graph_client = await get_graph_engine()
        (nodes, edges) = await graph_client.get_graph_data()

    # A relationship can introduce an endpoint before its node metadata is written.
    # Keep its ID in the visualization so the relationship still has both endpoints.
    formatted_nodes = []
    untyped_count = 0
    for node_id, properties in nodes:
        node_type = properties.get("type")
        if not isinstance(node_type, str) or not node_type.strip():
            node_type = "Node"
            untyped_count += 1
        name = properties.get("name")
        formatted_nodes.append(
            {
                "id": str(node_id),
                "label": name
                if isinstance(name, str) and name.strip()
                else f"{node_type}_{node_id}",
                "type": node_type,
                "properties": {
                    key: value
                    for key, value in properties.items()
                    if key not in {"id", "type", "name", "created_at", "updated_at"}
                    and value is not None
                },
            }
        )

    if untyped_count:
        logger.warning("Dataset graph contains %d nodes without a usable type", untyped_count)

    return {
        "nodes": formatted_nodes,
        "edges": [
            {
                "source": str(edge[0]),
                "target": str(edge[1]),
                "label": str(edge[2]),
            }
            for edge in edges
        ],
    }
