"""User-facing errors for Blockchain Research MCP."""


class BlockchainMCPError(Exception):
    """Base error raised for invalid arguments or missing corpus/resources."""


class ValidationError(BlockchainMCPError):
    """Raised when tool arguments are malformed or incompatible."""


class NotFoundError(BlockchainMCPError):
    """Raised when an entity ID cannot be resolved."""
