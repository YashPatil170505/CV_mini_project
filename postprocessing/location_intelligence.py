"""
postprocessing/location_intelligence.py

Maps recognized plates to parking zones with timestamps.
Provides parking occupancy tracking and analytics.
"""

from datetime import datetime
from collections import defaultdict


# ─────────────────────────────────────────────────────────────────────────────
# PARKING ZONE DEFINITIONS
# ─────────────────────────────────────────────────────────────────────────────

PARKING_ZONES = {
    "Zone-A": {"capacity": 50, "level": "Ground Floor", "type": "General"},
    "Zone-B": {"capacity": 30, "level": "Ground Floor", "type": "Reserved"},
    "Zone-C": {"capacity": 40, "level": "1st Floor",    "type": "General"},
    "Zone-D": {"capacity": 20, "level": "1st Floor",    "type": "VIP"},
    "Zone-E": {"capacity": 25, "level": "Basement",     "type": "General"},
}


# ─────────────────────────────────────────────────────────────────────────────
# PARKING MANAGER
# ─────────────────────────────────────────────────────────────────────────────

class ParkingManager:
    """
    Tracks vehicle entry/exit and parking occupancy per zone.

    Usage:
        pm = ParkingManager()
        pm.vehicle_entry("MH12AB1234", "Zone-A", camera_id="CAM-01")
        pm.vehicle_exit("MH12AB1234")
        print(pm.get_occupancy())
    """

    def __init__(self):
        # Active vehicles: plate → {zone, entry_time, camera_id}
        self.active_vehicles = {}

        # Event log: list of all entry/exit events
        self.event_log = []

        # Occupancy counter per zone
        self.occupancy = defaultdict(int)

    def vehicle_entry(self, plate_text, zone, camera_id="CAM-01"):
        """
        Register a vehicle entering a parking zone.

        Args:
            plate_text (str): Recognized plate (e.g., "MH12AB1234").
            zone (str): Parking zone (e.g., "Zone-A").
            camera_id (str): Which camera saw the vehicle.
        """
        plate = plate_text.upper()
        now   = datetime.now()

        # Check zone capacity
        zone_info = PARKING_ZONES.get(zone, {})
        capacity  = zone_info.get("capacity", 0)
        current   = self.occupancy[zone]

        if current >= capacity:
            return {
                "status": "full",
                "message": f"{zone} is at full capacity ({capacity} vehicles)."
            }

        # Log entry
        self.active_vehicles[plate] = {
            "zone":       zone,
            "entry_time": now,
            "camera_id":  camera_id
        }
        self.occupancy[zone] += 1

        event = {
            "type":      "ENTRY",
            "plate":     plate,
            "zone":      zone,
            "camera":    camera_id,
            "timestamp": now.isoformat(),
        }
        self.event_log.append(event)

        return {"status": "success", "event": event}

    def vehicle_exit(self, plate_text):
        """
        Register a vehicle leaving the parking lot.

        Returns:
            dict with duration_minutes and event details.
        """
        plate = plate_text.upper()
        now   = datetime.now()

        if plate not in self.active_vehicles:
            return {"status": "not_found", "message": f"{plate} not in active vehicles."}

        entry_data     = self.active_vehicles.pop(plate)
        zone           = entry_data["zone"]
        entry_time     = entry_data["entry_time"]
        duration_mins  = int((now - entry_time).total_seconds() / 60)

        self.occupancy[zone] = max(0, self.occupancy[zone] - 1)

        event = {
            "type":             "EXIT",
            "plate":            plate,
            "zone":             zone,
            "camera":           entry_data["camera_id"],
            "timestamp":        now.isoformat(),
            "duration_minutes": duration_mins
        }
        self.event_log.append(event)

        return {"status": "success", "event": event, "duration_minutes": duration_mins}

    def get_occupancy(self):
        """
        Return current occupancy for all zones.

        Returns:
            list of dicts with zone info and occupancy numbers.
        """
        result = []
        for zone_name, zone_info in PARKING_ZONES.items():
            capacity  = zone_info["capacity"]
            occupied  = self.occupancy[zone_name]
            available = capacity - occupied
            pct       = round((occupied / capacity) * 100, 1) if capacity > 0 else 0

            result.append({
                "zone":       zone_name,
                "level":      zone_info["level"],
                "type":       zone_info["type"],
                "capacity":   capacity,
                "occupied":   occupied,
                "available":  available,
                "occupancy_pct": pct,
                "status":     "full" if available == 0 else ("busy" if pct > 70 else "available")
            })
        return result

    def get_recent_events(self, limit=20):
        """Return most recent N events."""
        return self.event_log[-limit:][::-1]

    def get_active_vehicles(self):
        """Return list of all currently parked vehicles."""
        now = datetime.now()
        result = []
        for plate, data in self.active_vehicles.items():
            duration = int((now - data["entry_time"]).total_seconds() / 60)
            result.append({
                "plate":       plate,
                "zone":        data["zone"],
                "entry_time":  data["entry_time"].strftime("%H:%M:%S"),
                "duration_min": duration
            })
        return result

    def get_analytics(self):
        """Summary analytics for the dashboard."""
        total_capacity = sum(z["capacity"] for z in PARKING_ZONES.values())
        total_occupied = sum(self.occupancy.values())
        total_events   = len(self.event_log)
        entry_events   = [e for e in self.event_log if e["type"] == "ENTRY"]
        exit_events    = [e for e in self.event_log if e["type"] == "EXIT"]

        return {
            "total_capacity":  total_capacity,
            "total_occupied":  total_occupied,
            "total_available": total_capacity - total_occupied,
            "occupancy_pct":   round((total_occupied / total_capacity) * 100, 1) if total_capacity else 0,
            "total_events":    total_events,
            "total_entries":   len(entry_events),
            "total_exits":     len(exit_events),
            "active_vehicles": len(self.active_vehicles),
        }
