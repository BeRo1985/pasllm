(******************************************************************************
 *                                    PasLLM                                  *
 ******************************************************************************
 *                         Version see PasLLM.Version.inc                     *
 ******************************************************************************
 *                                   License                                  *
 *============================================================================*
 *                                                                            *
 * It is dual-licensed under the terms of the AGPL 3.0 license and            *
 * a commercial license for proprietary use. See the license.txt file in the  *
 * project root for details.                                                  *
 *                                                                            *
 ******************************************************************************
 *                               AGPL 3.0 license                             *
 *============================================================================*
 *                                                                            *
 * PasLLM - A LLM interference engine                                         *
 * Copyright (C) 2025-2025, Benjamin Rosseaux (benjamin@rosseaux.com)         *
 *                                                                            *
 *  This program is free software: you can redistribute it and/or modify      *
 *  it under the terms of the GNU Affero General Public License as published  *
 *  by the Free Software Foundation, either version 3 of the License, or      *
 *  (at your option) any later version.                                       *
 *                                                                            *
 *  This program is distributed in the hope that it will be useful,           *
 *  but WITHOUT ANY WARRANTY; without even the implied warranty of            *
 *  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the             *
 *  GNU Affero General Public License for more details.                       *
 *                                                                            *
 *  You should have received a copy of the GNU Affero General Public License  *
 *  along with this program.  If not, see <https://www.gnu.org/licenses/>.    *
 *                                                                            *
 ******************************************************************************
 *                              Commercial license                            *
 *============================================================================*
 *                                                                            *
 * Contact the author (benjamin@rosseaux.com) for details, as it is custom    *
 * for every use case.                                                        *
 *                                                                            *
 ******************************************************************************
 *                  General guidelines for code contributors                  *
 *============================================================================*
 *                                                                            *
 * 1. Make sure you are legally allowed to make a contribution under the same *
 *    license(s).                                                             *
 * 2. The license headers goes at the top of each source file, with           *
 *    appropriate copyright notice.                                           *
 * 3. After a pull request, check the status of your pull request on          *
      http://github.com/BeRo1985/PasLLM                                       *
 * 4. Write code, which is compatible with Delphi >=11.2 and FreePascal       *
 *    >= 3.3.1                                                                *
 * 5. Don't use Delphi-only, FreePascal-only or Lazarus-only libraries/units, *
 *    but if needed, make it out-ifdef-able.                                  *
 * 6. No use of third-party libraries/units as possible, but if needed, make  *
 *    it out-ifdef-able.                                                      *
 * 7. Try to use const when possible.                                         *
 * 8. Make sure to comment out writeln, used while debugging.                 *
 * 9. Make sure the code compiles on 32-bit and 64-bit platforms (x86-32,     *
 *    x86-64, ARM, ARM64, etc.).                                              *
 * 10. Make sure the code runs on platforms with weak and strong memory       *
 *     models without any issues.                                             *
 *                                                                            *
 ******************************************************************************)
unit PasLLM.Audio.MPEG.Layer12;
{$i PasLLM.inc}
{$ifdef fpc}
 {$if FPC_FULLVERSION>=30301}
  {$excessprecision off}
 {$ifend}
{$endif}

// Layer I and II of MPEG audio (11172-3, 2.4.1.5/6 and 2.4.3.2/3, with the bit allocation of 13818-3 for the lower
// sampling frequencies): the audio data of a frame read and requantized into the subband samples of its channels, 12
// slots for Layer I, 36 for Layer II. The bit allocation is kept apart, so that the multichannel extension, which
// codes its channels the way Layer II does, can read with the same tables.

interface

uses SysUtils,
     Math,
     PasLLM.Types,
     PasLLM.Audio.MPEG.Tables,
     PasLLM.Audio.MPEG.Common;

type { TPasLLMAudioMPEGLayer12Table }

     // A bit allocation table: how many subbands it has, and for each the bits of its allocation and where its codes
     // start in PasLLMAudioMPEGBitAllocationCodes
     TPasLLMAudioMPEGLayer12Table=record
      public
       Subbands:TPasLLMInt32;
       AllocationBits:array[0..PasLLMAudioMPEGSubbands-1] of TPasLLMUInt8;
       CodeOffsets:array[0..PasLLMAudioMPEGSubbands-1] of TPasLLMUInt8;
       // From groups of subbands, cut at aSubbands
       procedure Assign(const aGroups:array of TPasLLMAudioMPEGBitAllocationGroup;const aSubbands:TPasLLMInt32);
       // The allocation of subband aSubband read with this table, as its code (0, 2..16 bits, 17..19 grouped)
       function ReadAllocation(var aReader:TPasLLMAudioMPEGBitReader;const aSubband:TPasLLMInt32):TPasLLMUInt8;
     end;
     PPasLLMAudioMPEGLayer12Table=^TPasLLMAudioMPEGLayer12Table;

     // The allocation of the two channels of a frame, as its code (Layer I: bits-1, Layer II: the code of
     // PasLLMAudioMPEGBitAllocationCodes), 0 where a subband has no samples
     TPasLLMAudioMPEGLayer12Allocation=array[0..1,0..PasLLMAudioMPEGSubbands-1] of TPasLLMUInt8;
     PPasLLMAudioMPEGLayer12Allocation=^TPasLLMAudioMPEGLayer12Allocation;

// The table of Layer II a frame with aHeader uses (11172-3 B.2a to d, 13818-3 B.1)
procedure PasLLMAudioMPEGLayer2TableOf(const aHeader:TPasLLMAudioMPEGHeader;out aTable:TPasLLMAudioMPEGLayer12Table);

// The quantizer an allocation code stands for: its levels, the bits of one sample or of one group of three, and
// whether three samples are grouped
procedure PasLLMAudioMPEGLayer12Quantizer(const aCode:TPasLLMUInt8;out aLevels,aBits:TPasLLMInt32;out aGrouped:boolean);

// One sample of a quantizer, or three grouped ones, read and requantized into aValues (one or three)
procedure PasLLMAudioMPEGLayer12ReadSamples(var aReader:TPasLLMAudioMPEGBitReader;const aCode:TPasLLMUInt8;const aValues:PPasLLMDouble);

// The audio data of a Layer I frame read from aReader (which stands behind the header and the CRC) into the first 12
// slots of aSlots, one per channel of the header; the reader stands behind the samples afterwards. The multichannel
// extension needs more: aNormalized, where given, gets the samples before their scalefactors, aAllocation, where
// assigned, the allocation. aProtectedEnd is the bit after the part the CRC covers. False where the frame is too short
function PasLLMAudioMPEGLayer1Decode(const aHeader:TPasLLMAudioMPEGHeader;var aReader:TPasLLMAudioMPEGBitReader;
                                     const aSlots,aNormalized:array of PPasLLMAudioMPEGSubbandSlots;
                                     const aAllocation:PPasLLMAudioMPEGLayer12Allocation;out aProtectedEnd:TPasLLMSizeInt):boolean;

// The same for Layer II, 36 slots
function PasLLMAudioMPEGLayer2Decode(const aHeader:TPasLLMAudioMPEGHeader;var aReader:TPasLLMAudioMPEGBitReader;
                                     const aSlots,aNormalized:array of PPasLLMAudioMPEGSubbandSlots;
                                     const aAllocation:PPasLLMAudioMPEGLayer12Allocation;out aProtectedEnd:TPasLLMSizeInt):boolean;

implementation

type TPasLLMAudioMPEGLayer12Values=array[0..2] of TPasLLMDouble;
     PPasLLMAudioMPEGLayer12Values=^TPasLLMAudioMPEGLayer12Values;

{ TPasLLMAudioMPEGLayer12Table }

procedure TPasLLMAudioMPEGLayer12Table.Assign(const aGroups:array of TPasLLMAudioMPEGBitAllocationGroup;const aSubbands:TPasLLMInt32);
var GroupIndex,Index,Subband:TPasLLMInt32;
begin
 FillChar(AllocationBits,SizeOf(AllocationBits),#0);
 FillChar(CodeOffsets,SizeOf(CodeOffsets),#0);
 Subband:=0;
 for GroupIndex:=0 to length(aGroups)-1 do begin
  for Index:=1 to aGroups[GroupIndex].Subbands do begin
   if Subband<aSubbands then begin
    AllocationBits[Subband]:=aGroups[GroupIndex].AllocationBits;
    CodeOffsets[Subband]:=aGroups[GroupIndex].CodeOffset;
    inc(Subband);
   end;
  end;
 end;
 Subbands:=Subband;
end;

function TPasLLMAudioMPEGLayer12Table.ReadAllocation(var aReader:TPasLLMAudioMPEGBitReader;const aSubband:TPasLLMInt32):TPasLLMUInt8;
begin
 result:=PasLLMAudioMPEGBitAllocationCodes[CodeOffsets[aSubband]+aReader.Read(AllocationBits[aSubband])];
end;

procedure PasLLMAudioMPEGLayer2TableOf(const aHeader:TPasLLMAudioMPEGHeader;out aTable:TPasLLMAudioMPEGLayer12Table);
var ChannelBitrate:TPasLLMInt32;
begin
 if not aHeader.IsMPEG1 then begin

  // The lower sampling frequencies have one table for every bit rate
  aTable.Assign(PasLLMAudioMPEGBitAllocationLayer2MPEG2,30);

 end else begin

  // MPEG-1 chooses by the bit rate of one channel and the sampling frequency; the free format as at 192 kbit/s per
  // channel
  ChannelBitrate:=aHeader.Bitrate;
  if aHeader.Mode<>TPasLLMAudioMPEGChannelMode.Mono then begin
   ChannelBitrate:=ChannelBitrate div 2;
  end;
  if ChannelBitrate=0 then begin
   ChannelBitrate:=192;
  end;
  if ChannelBitrate<56 then begin
   if aHeader.SampleRateIndex=2 then begin
    aTable.Assign(PasLLMAudioMPEGBitAllocationLayer2MPEG1LowRate,12);
   end else begin
    aTable.Assign(PasLLMAudioMPEGBitAllocationLayer2MPEG1LowRate,8);
   end;
  end else if (ChannelBitrate>=96) and (aHeader.SampleRateIndex<>1) then begin
   aTable.Assign(PasLLMAudioMPEGBitAllocationLayer2MPEG1,30);
  end else begin
   aTable.Assign(PasLLMAudioMPEGBitAllocationLayer2MPEG1,27);
  end;

 end;
end;

procedure PasLLMAudioMPEGLayer12Quantizer(const aCode:TPasLLMUInt8;out aLevels,aBits:TPasLLMInt32;out aGrouped:boolean);
begin
 case aCode of
  17:begin
   aLevels:=3;
   aBits:=5;
   aGrouped:=true;
  end;
  18:begin
   aLevels:=5;
   aBits:=7;
   aGrouped:=true;
  end;
  19:begin
   aLevels:=9;
   aBits:=10;
   aGrouped:=true;
  end;
  0:begin
   aLevels:=0;
   aBits:=0;
   aGrouped:=false;
  end;
  else begin
   aLevels:=(1 shl aCode)-1;
   aBits:=aCode;
   aGrouped:=false;
  end;
 end;
end;

procedure PasLLMAudioMPEGLayer12ReadSamples(var aReader:TPasLLMAudioMPEGBitReader;const aCode:TPasLLMUInt8;const aValues:PPasLLMDouble);
var Levels,Bits,Index:TPasLLMInt32;
    Grouped:boolean;
    Code:TPasLLMUInt32;
begin
 PasLLMAudioMPEGLayer12Quantizer(aCode,Levels,Bits,Grouped);
 if Grouped then begin

  // Three samples in one code word, the first in its lowest digit to the base of the levels
  Code:=aReader.Read(Bits);
  for Index:=0 to 2 do begin
   PPasLLMAudioMPEGLayer12Values(aValues)^[Index]:=PasLLMAudioMPEGLayer12Requantize(Code mod TPasLLMUInt32(Levels),Levels);
   Code:=Code div TPasLLMUInt32(Levels);
  end;

 end else begin
  PPasLLMAudioMPEGLayer12Values(aValues)^[0]:=PasLLMAudioMPEGLayer12Requantize(aReader.Read(Bits),Levels);
 end;
end;

function PasLLMAudioMPEGLayer1Decode(const aHeader:TPasLLMAudioMPEGHeader;var aReader:TPasLLMAudioMPEGBitReader;
                                     const aSlots,aNormalized:array of PPasLLMAudioMPEGSubbandSlots;
                                     const aAllocation:PPasLLMAudioMPEGLayer12Allocation;out aProtectedEnd:TPasLLMSizeInt):boolean;
var Channels,Bound,Channel,Subband,Slot:TPasLLMInt32;
    Allocation:TPasLLMAudioMPEGLayer12Allocation;
    Scalefactors:array[0..1,0..PasLLMAudioMPEGSubbands-1] of TPasLLMDouble;
    Values:array[0..1] of TPasLLMDouble;
    Normalized:boolean;
begin
 Channels:=aHeader.Channels;
 Bound:=Min(aHeader.JointStereoBound,PasLLMAudioMPEGSubbands);
 if Channels=1 then begin
  Bound:=PasLLMAudioMPEGSubbands;
 end;
 Normalized:=length(aNormalized)>=Channels;

 // The allocation: 4 bits a subband and channel, below the bound of joint stereo; above it one for both. Allocation
 // 15 is forbidden and taken as none
 FillChar(Allocation,SizeOf(Allocation),#0);
 for Subband:=0 to PasLLMAudioMPEGSubbands-1 do begin
  for Channel:=0 to Channels-1 do begin
   if (Subband<Bound) or (Channel=0) then begin
    Allocation[Channel,Subband]:=aReader.Read(4);
    if Allocation[Channel,Subband]=15 then begin
     Allocation[Channel,Subband]:=0;
    end;
   end else begin
    Allocation[Channel,Subband]:=Allocation[0,Subband];
   end;
  end;
 end;
 aProtectedEnd:=aReader.Position;

 // A scalefactor for every subband that has samples
 FillChar(Scalefactors,SizeOf(Scalefactors),#0);
 FillChar(Values,SizeOf(Values),#0);
 for Subband:=0 to PasLLMAudioMPEGSubbands-1 do begin
  for Channel:=0 to Channels-1 do begin
   if Allocation[Channel,Subband]<>0 then begin
    Scalefactors[Channel,Subband]:=PasLLMAudioMPEGLayer12Scalefactor(aReader.Read(6));
   end else begin
    Scalefactors[Channel,Subband]:=0.0;
   end;
  end;
 end;

 // Twelve samples a subband, slot by slot; above the bound one sample for both channels, each with its own
 // scalefactor. Allocation n is n+1 bits, 2^(n+1)-1 levels
 for Slot:=0 to 11 do begin
  for Subband:=0 to PasLLMAudioMPEGSubbands-1 do begin
   for Channel:=0 to Channels-1 do begin
    if Allocation[Channel,Subband]=0 then begin
     Values[Channel]:=0.0;
    end else if (Subband<Bound) or (Channel=0) then begin
     Values[Channel]:=PasLLMAudioMPEGLayer12Requantize(aReader.Read(Allocation[Channel,Subband]+1),(1 shl (Allocation[Channel,Subband]+1))-1);
    end else begin
     Values[Channel]:=Values[0];
    end;
    aSlots[Channel]^[Slot,Subband]:=Values[Channel]*Scalefactors[Channel,Subband];
    if Normalized then begin
     aNormalized[Channel]^[Slot,Subband]:=Values[Channel];
    end;
   end;
  end;
 end;

 if assigned(aAllocation) then begin
  aAllocation^:=Allocation;
 end;
 result:=not aReader.Overrun;
end;

function PasLLMAudioMPEGLayer2Decode(const aHeader:TPasLLMAudioMPEGHeader;var aReader:TPasLLMAudioMPEGBitReader;
                                     const aSlots,aNormalized:array of PPasLLMAudioMPEGSubbandSlots;
                                     const aAllocation:PPasLLMAudioMPEGLayer12Allocation;out aProtectedEnd:TPasLLMSizeInt):boolean;
var Table:TPasLLMAudioMPEGLayer12Table;
    Channels,Bound,Channel,Subband,Granule,Part,Index,First,Second,Slot:TPasLLMInt32;
    Allocation:TPasLLMAudioMPEGLayer12Allocation;
    SCFSI:array[0..1,0..PasLLMAudioMPEGSubbands-1] of TPasLLMUInt8;
    Scalefactors:array[0..1,0..PasLLMAudioMPEGSubbands-1,0..2] of TPasLLMDouble;
    Values:TPasLLMAudioMPEGLayer12Values;
    Levels,Bits:TPasLLMInt32;
    Grouped,Normalized:boolean;
begin
 PasLLMAudioMPEGLayer2TableOf(aHeader,Table);
 Channels:=aHeader.Channels;
 Bound:=Min(aHeader.JointStereoBound,Table.Subbands);
 if Channels=1 then begin
  Bound:=Table.Subbands;
 end;
 Normalized:=length(aNormalized)>=Channels;

 // The allocation, read with the table; above the bound of joint stereo one for both channels
 FillChar(Allocation,SizeOf(Allocation),#0);
 for Subband:=0 to Table.Subbands-1 do begin
  for Channel:=0 to Channels-1 do begin
   if (Subband<Bound) or (Channel=0) then begin
    Allocation[Channel,Subband]:=Table.ReadAllocation(aReader,Subband);
   end else begin
    Allocation[Channel,Subband]:=Allocation[0,Subband];
   end;
  end;
 end;

 // Which of the three parts of the frame have scalefactors of their own
 FillChar(SCFSI,SizeOf(SCFSI),#0);
 for Subband:=0 to Table.Subbands-1 do begin
  for Channel:=0 to Channels-1 do begin
   if Allocation[Channel,Subband]<>0 then begin
    SCFSI[Channel,Subband]:=aReader.Read(2);
   end else begin
    SCFSI[Channel,Subband]:=0;
   end;
  end;
 end;
 aProtectedEnd:=aReader.Position;

 // The scalefactors: 00 three, 01 one for parts 0 and 1 and one for part 2, 10 one for all, 11 one for part 0 and
 // one for parts 1 and 2
 FillChar(Scalefactors,SizeOf(Scalefactors),#0);
 for Subband:=0 to Table.Subbands-1 do begin
  for Channel:=0 to Channels-1 do begin
   if Allocation[Channel,Subband]<>0 then begin
    case SCFSI[Channel,Subband] of
     0:begin
      Scalefactors[Channel,Subband,0]:=PasLLMAudioMPEGLayer12Scalefactor(aReader.Read(6));
      Scalefactors[Channel,Subband,1]:=PasLLMAudioMPEGLayer12Scalefactor(aReader.Read(6));
      Scalefactors[Channel,Subband,2]:=PasLLMAudioMPEGLayer12Scalefactor(aReader.Read(6));
     end;
     1:begin
      First:=aReader.Read(6);
      Second:=aReader.Read(6);
      Scalefactors[Channel,Subband,0]:=PasLLMAudioMPEGLayer12Scalefactor(First);
      Scalefactors[Channel,Subband,1]:=PasLLMAudioMPEGLayer12Scalefactor(First);
      Scalefactors[Channel,Subband,2]:=PasLLMAudioMPEGLayer12Scalefactor(Second);
     end;
     2:begin
      First:=aReader.Read(6);
      Scalefactors[Channel,Subband,0]:=PasLLMAudioMPEGLayer12Scalefactor(First);
      Scalefactors[Channel,Subband,1]:=PasLLMAudioMPEGLayer12Scalefactor(First);
      Scalefactors[Channel,Subband,2]:=PasLLMAudioMPEGLayer12Scalefactor(First);
     end;
     else begin
      First:=aReader.Read(6);
      Second:=aReader.Read(6);
      Scalefactors[Channel,Subband,0]:=PasLLMAudioMPEGLayer12Scalefactor(First);
      Scalefactors[Channel,Subband,1]:=PasLLMAudioMPEGLayer12Scalefactor(Second);
      Scalefactors[Channel,Subband,2]:=PasLLMAudioMPEGLayer12Scalefactor(Second);
     end;
    end;
   end;
  end;
 end;

 // Twelve granules of three samples a subband; above the bound the samples once for both channels, each with its own
 // scalefactors. Above the table, nothing
 FillChar(Values,SizeOf(Values),#0);
 for Granule:=0 to 11 do begin
  Part:=Granule shr 2;
  for Subband:=0 to PasLLMAudioMPEGSubbands-1 do begin
   for Channel:=0 to Channels-1 do begin
    if (Subband>=Table.Subbands) or (Allocation[Channel,Subband]=0) then begin
     Values[0]:=0.0;
     Values[1]:=0.0;
     Values[2]:=0.0;
    end else if (Subband<Bound) or (Channel=0) then begin
     PasLLMAudioMPEGLayer12Quantizer(Allocation[Channel,Subband],Levels,Bits,Grouped);
     if Grouped then begin
      PasLLMAudioMPEGLayer12ReadSamples(aReader,Allocation[Channel,Subband],@Values[0]);
     end else begin
      for Index:=0 to 2 do begin
       PasLLMAudioMPEGLayer12ReadSamples(aReader,Allocation[Channel,Subband],@Values[Index]);
      end;
     end;
    end;
    for Index:=0 to 2 do begin
     Slot:=(Granule*3)+Index;
     aSlots[Channel]^[Slot,Subband]:=Values[Index]*Scalefactors[Channel,Subband,Part];
     if Normalized then begin
      aNormalized[Channel]^[Slot,Subband]:=Values[Index];
     end;
    end;
   end;
  end;
 end;

 if assigned(aAllocation) then begin
  aAllocation^:=Allocation;
 end;
 result:=not aReader.Overrun;
end;

end.
